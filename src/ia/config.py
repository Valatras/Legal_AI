"""Configuration du modèle utilisé par l’agent."""

TINY = "ministral-3b-latest"
SMALL = "mistral-small-latest"
LARGE = "mistral-large-latest"

# Juge de sécurité avant l’Intake
SAFETY_MODEL = SMALL

# Intake agent
INTAKE_MODEL = SMALL

# Réponse directe
DIRECT_MODEL = SMALL

# Adversarial agents
DEFENSE_MODEL = SMALL
OPPOSING_MODEL = SMALL
JUDGE_MODEL = SMALL

# Relecture finale
REVIEW_MODEL = SMALL

# RAG
EMBED_MODEL = "mistral-embed"
RAG_DOCS = "src/fichier_rag"  # dossier des documents (avec metadata.json)
RAG_INDEX = ".legal_ai/chroma"  # où Chroma enregistre l'index
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
RAG_TOP_K = 5  # nombre de passages renvoyés par le tool
