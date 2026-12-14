"""Configuration du modèle utilisé par l’agent."""

TINY = "ministral-3b-latest"
SMALL = "mistral-small-latest"
LARGE = "mistral-large-latest"

# Intake agent
INTAKE_MODEL = LARGE

# Guardrail d'entrée de l'intake (src/ia/step1_intake/guardrails/)
# "blocklist_judge" : le juge n'est appelé que si un mot suspect est trouvé (peu coûteux)
# "judge_all" : blocklist stricte, puis le juge sur toutes les autres demandes
GUARDRAIL = "blocklist_judge"
GUARDRAIL_MODEL = TINY

# Réponse directe
DIRECT_MODEL = LARGE

# Adversarial agents
DEFENSE_MODEL = LARGE
OPPOSING_MODEL = LARGE
JUDGE_MODEL = LARGE

# Relecture finale
REVIEW_MODEL = LARGE

# RAG
EMBED_MODEL = "mistral-embed"
RAG_DOCS = "src/fichier_rag"  # dossier des documents (avec metadata.json)
RAG_INDEX = ".legal_ai/chroma"  # où Chroma enregistre l'index
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
RAG_TOP_K = 5  # nombre de passages renvoyés par le tool

# Hôtes autorisés et points d’entrée de la recherche officielle en français.
OFFICIAL_SOURCES = {
    "emploi.belgique.be": "/fr",
    "www.onem.be": "/sitemap-onem.xml",
}