# RAG Agent Complex

Assistant métier local en Python avec recherche documentaire, outils métier simulés et escalade humaine lorsque les preuves disponibles sont insuffisantes. Projet de portfolio conçu pour illustrer un pipeline RAG explicable et testable.

> **Périmètre :** démonstration pédagogique. La récupération est lexicale et pondérée par IDF ; aucune génération LLM ni base vectorielle n’est utilisée. Les commandes et profils intégrés sont fictifs.

## Fonctionnalités

- Indexation de documents Markdown, texte et PDF.
- Recherche documentaire lexicale pondérée par IDF, avec classement des résultats.
- Classification de requêtes et consultation de commandes fictives.
- Réponse extractive avec source et historique des étapes.
- Abstention/escalade humaine quand le score de recherche est insuffisant.
- API REST FastAPI (`/health`, `/ask`) et interface CLI (`ask`, `evaluate`).
- Évaluation reproductible sur un jeu de questions d’exemple.

## Prérequis

- Python 3.10 ou supérieur
- `pip`

## Installation

```bash
git clone https://github.com/Angelo-The-S/rag-agent-complex.git
cd rag-agent-complex
python -m venv .venv
```

Active l’environnement puis installe le projet :

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

```bash
# macOS / Linux
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Démarrer l’API

```bash
uvicorn rag_agent_complex.api:app --reload --host 127.0.0.1 --port 8001
```

- Santé : [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)
- Documentation interactive : [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

Exemple de requête :

```bash
curl -X POST http://127.0.0.1:8001/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Quel est le délai pour soumettre une demande de remboursement ?"}'
```

## Utiliser la CLI

```bash
rag-agent-complex ask "Quel est le délai pour soumettre une demande de remboursement ?"
rag-agent-complex evaluate
```

Les chemins par défaut sont calculés depuis le dossier du projet : la CLI et l’API peuvent donc être lancées depuis un autre répertoire. Pour évaluer un jeu de questions différent, utilise `rag-agent-complex evaluate --questions chemin/vers/questions.json`.

## Documents et évaluation

Ajoute les documents `.md`, `.txt` ou `.pdf` dans `data/documents/`. Le jeu de questions fourni se trouve dans `data/evaluation/questions.json`. Les métriques d’évaluation sont indicatives et ne représentent pas une mesure validée sur un corpus métier réel.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Architecture

```text
rag_agent_complex/
├── api/fastapi_app.py   # modèles, outils, récupération, agent et endpoints
└── cli.py               # commandes ask et evaluate
data/
├── documents/           # corpus de démonstration
└── evaluation/          # questions et réponses de référence
tests/                   # tests unitaires de l’agent et de la CLI
```

## Limites et sécurité

- Le classement lexical ne comprend pas les paraphrases aussi bien qu’un modèle sémantique.
- La réponse est extraite des documents ; il n’y a pas de génération par LLM, de mémoire ni de base vectorielle.
- Les données de commandes et de profils sont simulées et codées en dur.
- Il n’y a ni authentification, ni persistance, ni filtrage de données personnelles : ne pas exposer l’API sur un réseau public et ne pas y charger de données sensibles.
- Le score de confiance est un indicateur heuristique, pas une probabilité calibrée.

## Licence

Distribué sous licence MIT. Voir [LICENSE](LICENSE).
