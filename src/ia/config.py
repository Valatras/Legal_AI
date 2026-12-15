"""Configuration du modèle utilisé par l’agent."""

TINY = "ministral-3b-latest"
SMALL = "mistral-small-latest"
LARGE = "mistral-large-latest"

# Intake agent
INTAKE_MODEL = SMALL
# Exemples montrés à l'Intake pour le classement (step1_intake/intake.py, EXAMPLES) :
# 0 = zero-shot, 1 = one-shot, 6 = few-shot (tous les exemples)
INTAKE_SHOTS = 1  # one-shot: le meilleur sur dev et test (eval/ablation_table.md)

# Guardrail d'entrée de l'intake (src/ia/step1_intake/guardrails/)
# "blocklist_judge" : le juge n'est appelé que si un mot suspect est trouvé (peu coûteux)
# "judge_all" : blocklist stricte, puis le juge sur toutes les autres demandes
GUARDRAIL = "blocklist_judge"
GUARDRAIL_MODEL = TINY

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

# Hôtes autorisés et points d’entrée de la recherche officielle en français.
OFFICIAL_SOURCES = {
    "emploi.belgique.be": "/fr",
    "www.onem.be": "/sitemap-onem.xml",
}
