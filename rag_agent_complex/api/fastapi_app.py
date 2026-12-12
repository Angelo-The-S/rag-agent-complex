""" FastAPI application pour rag-agent-complex. """

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import uvicorn
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_path(path: str | Path) -> Path:
    """Resolve relative data paths from the project root, not the shell cwd."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_tools(index: dict) -> dict:
    """Create a fresh tool set for one API or CLI application instance."""
    return {
        "search": SearchTool(index),
        "order": OrderStatusTool(),
        "profile": UserProfileTool(),
        "escalade": EscaladeTool(),
    }

app = FastAPI(
    title="rag-agent-complex API",
    description="Agent IA complexe - classification, outils, escalade, traçabilité",
    version="1.0.0",
)


# --- Schémas Pydantic ---

class Question(BaseModel):
    """Question à poser à l'agent."""
    question: str = Field(..., description="La question de l'utilisateur")
    contexte: Optional[str] = Field(None, description="Contexte optionnel")


class OutilResultat(BaseModel):
    """Résultat d'un outil exécuté."""
    succes: bool = Field(..., description="Si l'outil a réussi")
    donnees: Optional[Dict[str, Any]] = Field(None, description="Données retournées")
    confiance: Optional[float] = Field(None, ge=0, le=1, description="Confiance de l'outil")
    erreur: Optional[str] = Field(None, description="Message d'erreur le cas échéant")
    source: Optional[str] = Field(None, description="Source associée")


class EtapesAgent(BaseModel):
    """État d'une étape de l'agent."""
    num_etape: int = Field(..., description="Numéro d'étape")
    action: str = Field(..., description="Action effectuée")
    resultat: Optional[OutilResultat] = Field(None, description="Résultat de l'action")
    timestamp: Optional[str] = Field(None, description="Horodatage")


class ReponseAgent(BaseModel):
    """Réponse structurée de l'agent."""
    reponse: str = Field(..., description="La réponse générée pour l'utilisateur")
    source: Optional[str] = Field(None, description="Source document citée")
    confiance: float = Field(..., ge=0, le=1, description="Score de confiance global (0-1)")
    categorie: Optional[str] = Field(None, description="Catégorie de demande")
    etape_actuelle: int = Field(..., description="Numéro d'étape actuelle")
    total_etapes: int = Field(..., description="Nombre total d'étapes prévues")
    abstient: bool = Field(False, description="Vrai si aucune preuve trouvée")
    historique: List[EtapesAgent] = Field(
        default_factory=list, description="Historique des étapes exécutées"
    )
    necessite_humain: bool = Field(
        False, description="Vrai si intervention humaine requise"
    )


# --- Outils de l'agent ---

class SearchTool:
    """Outil de recherche lexicale pondérée par IDF."""

    def __init__(self, index: dict):
        self.index = index

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Rechercher des documents pertinents."""
        import re
        query_tokens = [t.lower() for t in re.findall(r"\w+", query)]
        query_terms = set(query_tokens)
        idf = self.index.get("idf", {})
        total_weight = sum(idf.get(term, 1.0) for term in query_terms) or 1.0
        scores = []

        for i, chunk in enumerate(self.index.get("chunks", [])):
            doc_text = chunk.get("text", "")
            doc_tokens = [t.lower() for t in re.findall(r"\w+", doc_text)]
            doc_terms = set(doc_tokens)
            score_normalise = sum(
                idf.get(term, 1.0) for term in query_terms & doc_terms
            ) / total_weight
            scores.append(
                {"id": i, "score": score_normalise, "text": doc_text, "source": chunk.get("source", "inconnu")}
            )

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]


class OrderStatusTool:
    """Outil de consultation de statut de commande fictif."""

    def __init__(self):
        # Données fictives de commandes
        self.commands = {
            "CMD-001": {"client": "M. Dupont", "statut": "en_cours", "date_livraison": "2024-02-15"},
            "CMD-002": {"client": "Mme Martin", "statut": "livree", "date_livraison": "2024-01-20"},
            "CMD-003": {"client": "M. Bernard", "statut": "en_attente", "date_livraison": None},
        }

    def get_status(self, order_id: str) -> OutilResultat:
        """Récupérer le statut d'une commande."""
        if order_id in self.commands:
            cmd = self.commands[order_id]
            return OutilResultat(
                succes=True,
                donnees={"order_id": order_id, "client": cmd["client"], "statut": cmd["statut"], "date_livraison": cmd["date_livraison"]},
                confiance=1.0,
            )
        else:
            return OutilResultat(
                succes=False,
                erreur=f"Commande {order_id} introuvable",
                confiance=0.0,
            )


class UserProfileTool:
    """Outil de récupération profil utilisateur."""

    def __init__(self):
        self.profiles = {
            "USER-001": {"nom": "Jean Dupont", "role": "client", "niveau": "standard"},
            "USER-002": {"nom": "Marie Martin", "role": "client premium", "niveau": "premium"},
        }

    def get_profile(self, user_id: str) -> OutilResultat:
        """Récupérer le profil utilisateur."""
        if user_id in self.profiles:
            prof = self.profiles[user_id]
            return OutilResultat(
                succes=True,
                donnees={"user_id": user_id, "nom": prof["nom"], "role": prof["role"], "niveau": prof["niveau"]},
                confiance=1.0,
            )
        else:
            return OutilResultat(
                succes=False,
                erreur=f"Utilisateur {user_id} introuvable",
                confiance=0.0,
            )


class EscaladeTool:
    """Outil de demande d'escalade humaine."""

    def __init__(self):
        self.escalades = []

    def escalader(self, ticket_id: str, raison: str, details: Optional[Dict] = None) -> OutilResultat:
        """Marquer un ticket pour escalade humaine."""
        escalade = {
            "ticket_id": ticket_id,
            "raison": raison,
            "details": details or {},
            "statut": "en_attente_humain",
            "cree_a": __import__("datetime").datetime.now().isoformat(),
        }
        self.escalades.append(escalade)
        return OutilResultat(
            succes=True,
            donnees=escalade,
            confiance=0.9,
            source="system",
        )


# --- Chargement des documents ---

def load_documents(doc_dir: str | Path = "data/documents") -> list:
    """Charger les documents depuis un repertoire."""
    import os
    doc_dir = resolve_data_path(doc_dir)
    chunks = []
    if not os.path.exists(doc_dir):
        return chunks
    for fname in sorted(os.listdir(doc_dir)):
        if fname.endswith((".md", ".txt", ".pdf")):
            fpath = os.path.join(doc_dir, fname)
            try:
                if fname.endswith(".pdf"):
                    try:
                        from pypdf import PdfReader
                    except ImportError as exc:
                        raise RuntimeError("Installez pypdf pour lire les documents PDF") from exc
                    reader = PdfReader(fpath)
                    for page in reader.pages:
                        text = page.extract_text()
                        if text:
                            chunks.append({"text": text, "source": fname})
                else:
                    with open(fpath, "r", encoding="utf-8") as f:
                        text = f.read()
                        if text.strip():
                            chunks.append({"text": text, "source": fname})
            except Exception as e:
                print(f"Erreur de lecture ({fname}): {e}")
    return chunks


def build_index(chunks: list) -> dict:
    """Build index à partir des chunks."""
    from collections import Counter
    import re
    import math

    chunk_list = []
    doc_freq = Counter()

    for chunk in chunks:
        tokens = [t.lower() for t in re.findall(r"\w+", chunk["text"])]
        doc_freq.update(set(tokens))
        chunk_list.append(chunk)

    N = len(chunk_list)
    idf = {}
    for token, freq in doc_freq.items():
        idf[token] = math.log((N + 1) / (freq + 1)) + 1

    return {"idf": idf, "chunks": chunk_list, "N": N}


# --- Outils utilitaires ---

def get_tool(tools: dict, name: str):
    """Récupérer un outil du dictionnaire tools."""
    tool = tools.get(name)
    if tool is None:
        return None
    # Si c'est déjà un objet avec méthodes, le retourner tel quel
    if hasattr(tool, "search") or hasattr(tool, "get_status"):
        return tool
    # Sinon supposer que c'est un dict
    return tool


# --- Moteur d'agent ---

def execute_etape(etape_num: int, question: str, index: dict, tools: dict, historique: list) -> dict:
    """Exécuter une étape spécifique de l'agent."""
    etape_record = {"num_etape": etape_num, "action": "", "resultat": None, "timestamp": __import__("datetime").datetime.now().isoformat()}

    if etape_num == 1:
        # Étape 1: Classification de la demande
        etape_record["action"] = "classification"
        question_lower = question.lower()

        # Classification simple basée sur mots-clés
        if any(mot in question_lower for mot in ["prix", "coût", "tarif", "budget", "combien"]):
            categorie = "financier"
            confiance_categ = 0.8
        elif any(mot in question_lower for mot in ["statut", "en cours", "livrée", "en attente", "commande"]):
            categorie = "logistique"
            confiance_categ = 0.8
        elif any(mot in question_lower for mot in ["procédure", "comment faire", "étapes", "demander"]):
            categorie = "procédure"
            confiance_categ = 0.8
        elif any(mot in question_lower for mot in ["remboursement", "frais"]):
            categorie = "financier"
            confiance_categ = 0.8
        else:
            categorie = "général"
            confiance_categ = 0.5

        etape_record["resultat"] = OutilResultat(
            succes=True,
            donnees={"categorie": categorie, "confiance": confiance_categ},
            confiance=confiance_categ,
        )

    elif etape_num == 2:
        # Étape 2: Recherche documentaire
        etape_record["action"] = "recherche_documentaire"
        query = question

        # Utiliser l'outil search
        search_tool = get_tool(tools, "search")
        if search_tool and hasattr(search_tool, "search"):
            results = search_tool.search(query, top_k=3)
        else:
            results = SearchTool(index).search(query, top_k=3)

        etape_record["resultat"] = OutilResultat(
            succes=True,
            donnees={"resultats": results, "meilleur": results[0] if results else None},
            confiance=results[0]["score"] if results else 0.0,
        )

    elif etape_num == 3:
        # Étape 3: Consulter statut commande si pertinent
        etape_record["action"] = "consultation_statut"

        # Vérifier si la question concerne une commande
        question_lower = question.lower()
        if any(mot in question_lower for mot in ["commande", "statut", "livraison"]):
            # Extraire eventuellement un order ID
            import re
            order_match = re.search(r"[A-Z]{3,}-\d+", question)
            order_id = order_match.group(0) if order_match else None

            order_tool = get_tool(tools, "order")
            if order_id and order_tool and hasattr(order_tool, "get_status"):
                statut_resultat = order_tool.get_status(order_id)
                etape_record["resultat"] = statut_resultat
            else:
                # Fallback dict-style
                if order_id and "order" in tools and isinstance(tools["order"], dict):
                    ordre = tools["order"].get(order_id)
                    if ordre:
                        etape_record["resultat"] = OutilResultat(
                            succes=True,
                            donnees={"order_id": order_id, "statut": ordre.get("statut", "inconnu"), "client": ordre.get("client", "inconnu"),
                                     },
                            confiance=1.0,
                        )
                    else:
                        etape_record["resultat"] = OutilResultat(
                            succes=False,
                            erreur=f"Commande {order_id} introuvable"
                        )
                else:
                    etape_record["resultat"] = OutilResultat(
                        succes=True, donnees={"note": "Pas de question de commande détectée"}, confiance=0.7
                    )
        else:
            etape_record["resultat"] = OutilResultat(
                succes=True, donnees={"note": "Pas de question de commande détectée"}, confiance=0.7
            )

    elif etape_num == 4:
        # Étape 4: Génération de réponse
        etape_record["action"] = "generation_reponse"

        # Reuse the search result from step 2 instead of running retrieval twice.
        search_results = []
        category = "général"
        order_result = None
        for previous_step in historique:
            previous_result = previous_step.get("resultat")
            if not previous_result or not getattr(previous_result, "succes", False):
                continue
            data = previous_result.donnees or {}
            if previous_step.get("action") == "classification":
                category = data.get("categorie", category)
            elif previous_step.get("action") == "recherche_documentaire":
                search_results = data.get("resultats", [])
            elif previous_step.get("action") == "consultation_statut":
                if data.get("statut"):
                    order_result = previous_result

        search_tool = get_tool(tools, "search")
        if search_tool and hasattr(search_tool, "search"):
            results = search_results
        else:
            results = SearchTool(index).search(question, top_k=3)

        meilleur = results[0] if results else None
        has_document_evidence = bool(
            meilleur
            and meilleur["score"] >= 0.15
            and has_relevant_terms(question, meilleur["text"])
        )
        pieces = [f"Catégorie détectée : {category}"]
        source = None
        confidence = 0.0

        if order_result:
            order_data = order_result.donnees or {}
            pieces.append(
                f"Commande {order_data.get('order_id')}: {order_data.get('statut')}"
            )
            source = "outil_commande"
            confidence = order_result.confiance or 0.0
        elif has_document_evidence:
            source = meilleur["source"]
            confidence = meilleur["score"]
            passage = extract_relevant_passage(question, meilleur["text"])
            pieces = [f"Catégorie détectée : {category}", passage]
            pieces.append(f"Source : {source}")

        reponse = " ".join(pieces)

        # Vérifier si besoin d'escalade (seulement si pas de résultats pertinents)
        besoin_escalade = not order_result and not has_document_evidence

        if besoin_escalade:
            escalade_tool = get_tool(tools, "escalade")
            ticket_id = None
            if escalade_tool and hasattr(escalade_tool, "escalader"):
                escalade = escalade_tool.escalader(
                    ticket_id="TICKET-TEMPORAIRE",
                    raison="Informations insuffisantes pour répondre avec certitude",
                    details={"question": question, "score_recherche": results[0]["score"] if results else 0}
                )
                ticket_id = (escalade.donnees or {}).get("ticket_id")
            reponse += "\nValidation humaine requise."
            if ticket_id:
                reponse += f" Ticket : {ticket_id}."
            etape_record["resultat"] = OutilResultat(
                succes=True,
                donnees={
                    "reponse": reponse,
                    "escalade": True,
                    "source": source,
                    "categorie": category,
                },
                confiance=0.4,
            )
            return {"reponse_agent": ReponseAgent(
                reponse=reponse,
                source=source,
                confiance=0.4,
                categorie=category,
                etape_actuelle=4,
                total_etapes=5,
                abstient=False,
                historique=[EtapesAgent(**r) for r in historique] + [etape_record],
                necessite_humain=True,
            )}

        etape_record["resultat"] = OutilResultat(
            succes=True,
            donnees={
                "reponse": reponse,
                "source": source,
                "categorie": category,
            },
            confiance=confidence,
        )

    else:
        etape_record["action"] = "etape_inconnue"
        etape_record["resultat"] = OutilResultat(succes=False, erreur=f"Étape {etape_num} non définie")

    return {"reponse_agent": None, "etape_record": etape_record}


def run_agent(question: str, index: dict, tools: dict, max_etapes: int = 5) -> ReponseAgent:
    """Exécuter l'agent complète sur une question."""
    historique = []
    etape_courante = 1

    while etape_courante <= max_etapes:

        # Exécuter l'étape
        result = execute_etape(etape_courante, question, index, tools, historique)

        if result.get("reponse_agent"):
            # L'agent a généré une réponse (peut-être avec escalade)
            return result["reponse_agent"]

        # Ajouter à l'historique
        if "etape_record" in result:
            historique.append(result["etape_record"])

        # Vérifier si on doit s'arrêter (étape échouée)
        etape_record = result.get("etape_record", {})
        if etape_record:
            resultat = etape_record.get("resultat")
            if resultat and hasattr(resultat, "succes") and resultat.succes is False:
                break

        # Si on atteint l'étape 4, on a notre réponse et on s'arrête
        if etape_courante == 4:
            # Step 4 a généré une réponse dans etape_record
            etape_record_resultat = etape_record.get("resultat")
            if etape_record_resultat and hasattr(etape_record_resultat, "donnees") and etape_record_resultat.donnees:
                reponse_text = etape_record_resultat.donnees.get("reponse", "Aucune réponse générée")
                escalade = etape_record_resultat.donnees.get("escalade", False)
            else:
                reponse_text = "Aucune réponse générée"
                escalade = False

            response_confidence = (etape_record_resultat.confiance or 0.0) if etape_record_resultat else 0.0
            return ReponseAgent(
                reponse=reponse_text,
                source=etape_record_resultat.donnees.get("source"),
                confiance=response_confidence,
                categorie=etape_record_resultat.donnees.get("categorie", "général"),
                etape_actuelle=4,
                total_etapes=max_etapes,
                abstient=False,
                historique=historique,
                necessite_humain=escalade,
            )

        etape_courante += 1

    # Si on sort de la boucle sans avoir retourné de réponse
    return ReponseAgent(
        reponse="Je n'ai pas pu générer de réponse après épuisement des étapes disponibles.",
        source=None,
        confiance=0.0,
        categorie="général",
        etape_actuelle=max_etapes,
        total_etapes=max_etapes,
        abstient=True,
        historique=[EtapesAgent(**r) for r in historique],
        necessite_humain=False,
    )


def extract_relevant_passage(question: str, document: str, max_chars: int = 320) -> str:
    """Return the highest-overlap sentence window instead of the full document."""
    import re

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", document) if part.strip()]
    query_terms = set(re.findall(r"\w+", question.lower()))
    query_terms.difference_update({
        "quel", "quelle", "quels", "quelles", "est", "sont", "le", "la", "les",
        "un", "une", "des", "de", "du", "pour", "dans", "sur", "à", "au",
        "aux", "et", "ou", "comment", "dois", "doit", "puis", "je",
    })
    if "délai" in query_terms or "delai" in query_terms:
        query_terms.update({"jour", "jours"})
    if "durée" in query_terms or "duree" in query_terms:
        query_terms.update({"mois", "année", "ans"})
    if not sentences:
        return document.strip()[:max_chars]

    def overlap(sentence: str) -> int:
        terms = set(re.findall(r"\w+", sentence.lower()))
        return sum(1 for token in query_terms if token in terms)

    ranked = sorted(
        (item for item in enumerate(sentences) if not item[1].lstrip().startswith("#")),
        key=lambda item: (overlap(item[1]), -len(item[1])),
        reverse=True,
    ) or list(enumerate(sentences))
    best_index = ranked[0][0]
    # Keep one neighboring sentence when it supplies the requested fact (for
    # example, a heading followed by a value), while avoiding whole documents.
    selected = sentences[best_index]
    if len(selected) <= max_chars:
        return selected
    sentence = sentences[best_index]
    return sentence[: max_chars - 1].rsplit(" ", 1)[0] + "…"


def has_relevant_terms(question: str, document: str) -> bool:
    """Require overlap on meaningful query terms to avoid irrelevant answers."""
    import re

    stop_words = {
        "quel", "quelle", "quels", "quelles", "est", "sont", "le", "la", "les",
        "un", "une", "des", "de", "du", "pour", "dans", "sur", "à", "au",
        "aux", "et", "ou", "comment", "dois", "doit", "puis", "je",
    }
    query_terms = set(re.findall(r"\w+", question.lower())) - stop_words
    document_terms = set(re.findall(r"\w+", document.lower()))
    if not query_terms:
        return False
    return len(query_terms & document_terms) >= min(2, len(query_terms))


# --- Endpoints API ---

@app.on_event("startup")
def startup_event():
    """Charger les documents et initialiser les outils au démarrage."""
    # Charger documents
    doc_dir = resolve_data_path("data/documents")
    chunks = load_documents(doc_dir)
    if chunks:
        index = build_index(chunks)
        print(f"✅ {len(chunks)} chunks chargés et indexés")
    else:
        index = {"idf": {}, "chunks": [], "N": 0}
        print("⚠️ Aucun document trouvé dans data/documents")

    configure_app(app, index)


def configure_app(application: FastAPI, index: dict) -> None:
    """Install an index and isolated tools on a FastAPI application."""
    application.state.index = index
    application.state.tools = create_tools(index)


@app.get("/health", response_model=Dict[str, str])
def health():
    """Vérification de santé de l'API."""
    index = getattr(app.state, "index", {"chunks": []})
    return {"status": "ok", "chunks": str(len(index.get("chunks", [])))}


@app.post("/ask", response_model=ReponseAgent)
def ask_question(payload: Question):
    """Poser une question à l'agent IA."""
    index = getattr(app.state, "index", {"chunks": []})
    tools = getattr(app.state, "tools", {})

    if not payload.question.strip():
        raise HTTPException(status_code=422, detail="La question ne peut pas être vide")

    if not index.get("chunks"):
        raise HTTPException(status_code=503, detail="Aucun document chargé")

    reponse = run_agent(payload.question, index, tools, max_etapes=5)
    return reponse


# Point d'entrée main
def main():
    """Lancer l'application uvicorn."""
    uvicorn.run(app, host="127.0.0.1", port=8001)


if __name__ == "__main__":
    main()
