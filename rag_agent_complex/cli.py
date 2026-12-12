""" CLI commands pour rag-agent-complex. """

import argparse
import sys
import json
from pathlib import Path
from .api import run_agent, load_documents, build_index, create_tools
from .api.fastapi_app import resolve_data_path


def cmd_ask(question):
    """Commande CLI : poser une question à l'agent."""
    # Charger index et outils
    doc_dir = resolve_data_path("data/documents")
    chunks = load_documents(doc_dir)
    if not chunks:
        print("Aucun document trouvé dans data/documents")
        print("Ajoutez des fichiers .md, .txt ou .pdf dans data/documents/")
        return

    index = build_index(chunks)
    tools = create_tools(index)

    reponse = run_agent(question, index, tools, max_etapes=5)

    print(f"\n❓ Question: {question}")
    print(f"💡 Réponse: {reponse.reponse}")
    print(f"🎯 Confiance: {reponse.confiance:.2f}")
    print(f"🏷️ Catégorie: {reponse.categorie}")
    print(f"📄 Source: {reponse.source or 'Non spécifiée'}")
    print(f"🔢 Étape: {reponse.etape_actuelle}/{reponse.total_etapes}")
    
    if reponse.abstient:
        print("⚠️ L'agent n'a pas trouvé de preuve suffisante.")
    
    if reponse.necessite_humain:
        print("👤 Intervention humaine requise.")
    
    # Afficher l'historique des étapes
    if reponse.historique:
        print(f"\n📋 Historique ({len(reponse.historique)} étapes):")
        for etape in reponse.historique:
            resultat_info = ""
            if etape.resultat and etape.resultat.succes:
                if etape.resultat.donnees:
                    if "categorie" in etape.resultat.donnees:
                        resultat_info = f"catégorie={etape.resultat.donnees['categorie']}"
                    elif "statut" in etape.resultat.donnees:
                        resultat_info = f"statut={etape.resultat.donnees['statut']}"
                    else:
                        resultat_info = f"succès"
            elif etape.resultat and etape.resultat.erreur:
                resultat_info = f"erreur={etape.resultat.erreur[:50]}"
            print(f"   {etape.num_etape}. {etape.action} - {resultat_info}")


def cmd_evaluate(questions_file):
    """Commande CLI : évaluer sur un jeu de questions."""
    questions_file = resolve_data_path(questions_file)
    if not questions_file.exists():
        print(f"Fichier {questions_file} introuvable")
        return 1

    with open(questions_file, "r", encoding="utf-8") as f:
        dataset = json.load(f).get("questions", [])

    # Charger index et outils
    doc_dir = resolve_data_path("data/documents")
    chunks = load_documents(doc_dir)
    if not chunks:
        print("Aucun document trouvé")
        return 1

    index = build_index(chunks)
    tools = create_tools(index)

    # Métriques
    total = len(dataset)
    correct = 0
    citations = 0
    escalades = 0
    mrr_sum = 0.0
    étapes_par_question = []

    for i, item in enumerate(dataset):
        question = item["question"]
        expected_answer = item.get("expected_answer", "")
        expected_source = item.get("expected_source", "")

        reponse = run_agent(question, index, tools, max_etapes=5)

        # Vérification si réponse contient la réponse attendue
        if expected_answer and expected_answer.lower() in reponse.reponse.lower():
            correct += 1

        # Citation
        if expected_source and reponse.source == expected_source:
            citations += 1

        # Éscale humaine
        if reponse.necessite_humain:
            escalades += 1

        # MRR simplifié
        retrieved_sources = []
        for etape in reponse.historique:
            if etape.action == "recherche_documentaire" and etape.resultat:
                results = (etape.resultat.donnees or {}).get("resultats", [])
                retrieved_sources = [result.get("source") for result in results]
                break
        if expected_source == reponse.source and expected_source not in retrieved_sources:
            mrr_sum += 1.0
        elif expected_source in retrieved_sources:
            mrr_sum += 1.0 / (retrieved_sources.index(expected_source) + 1)

        # Nombre d'étapes utilisées
        étapes_par_question.append(reponse.etape_actuelle)

    accuracy = correct / total if total > 0 else 0.0
    mrr = mrr_sum / total if total > 0 else 0.0
    citation_cov = citations / total if total > 0 else 0.0
    escalade_rate = escalades / total if total > 0 else 0.0
    avg_etapes = sum(étapes_par_question) / len(étapes_par_question) if étapes_par_question else 0

    print(f"\nMétriques d'évaluation ({total} questions):")
    print(f"   Réponses contenant le résultat attendu: {accuracy:.4f} ({correct}/{total})")
    print(f"   MRR: {mrr:.4f}")
    print(f"   Couverture des citations: {citation_cov:.4f} ({citations}/{total})")
    print(f"   Taux d'escalade humaine: {escalade_rate:.4f} ({escalades}/{total})")
    print(f"   Nombre moyen d'étapes: {avg_etapes:.1f}")
    return 0


def main():
    """Point d'entrée CLI."""
    parser = argparse.ArgumentParser(description="CLI pour rag-agent-complex")
    subparsers = parser.add_subparsers(dest="command", help="Commande disponible")

    p_ask = subparsers.add_parser("ask", help="Poser une question à l'agent")
    p_ask.add_argument("question", type=str, help="La question")

    p_evaluate = subparsers.add_parser("evaluate", help="Évaluer sur un jeu de questions")
    p_evaluate.add_argument("--questions", default="data/evaluation/questions.json", help="Fichier jeu évaluation")

    args = parser.parse_args()

    if args.command == "ask":
        cmd_ask(args.question)
    elif args.command == "evaluate":
        sys.exit(cmd_evaluate(args.questions))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
