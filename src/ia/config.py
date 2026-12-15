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


def _source(path: str, category: str, priority: int, topics: str) -> dict:
    """Décrit un point d’entrée HTTPS et ses mots-clés de sélection."""
    return dict(path=path, category=category, priority=priority, topics=topics.split())


OFFICIAL_SOURCES = {
    # 1. Textes, jurisprudence et institutions compétentes.
    "emploi.belgique.be": _source("/fr", "institution", 1,
        "contrat licenciement préavis salaire harcèlement congé règlement CCT inspection"),
    "www.onem.be": _source("/sitemap-onem.xml", "institution", 1,
        "ONEM chômage chômeur eC3 allocation interruption parental crédit temps carrière"),
    "www.ejustice.just.fgov.be": _source("/cgi/welcome.pl", "legislation", 1,
        "loi arrêté moniteur justel législation réforme consolidation"),
    "cnt-nar.be": _source("/fr/documents/montants-des-cct", "institution", 1,
        "CNT CCT minimum RMMMG barème salaire interprofessionnel indexation"),
    "www.socialsecurity.be": _source("/employer/instructions/dmfa/fr/latest", "institution", 1,
        "Dimona DmfA cotisation déclaration sécurité sociale instruction"),
    "www.onss.be": _source("/", "institution", 1, "ONSS Dimona DmfA cotisation"),
    "www.belgium.be": _source("/fr/emploi", "institution", 1, "emploi démarche fédéral"),
    "eur-lex.europa.eu": _source("/homepage.html?locale=fr", "legislation", 1,
        "directive européen européenne union EUR-Lex"),
    "www.inami.fgov.be": _source("/fr", "institution", 1, "INAMI incapacité invalidité indemnité mutualité"),
    "www.fedris.be": _source("/fr", "institution", 1, "Fedris accident maladie professionnelle"),
    "www.unia.be": _source("/fr", "institution", 1, "Unia discrimination racisme handicap origine"),
    "igvm-iefh.belgium.be": _source("/fr", "institution", 1, "genre sexe grossesse maternité IEFH égalité"),
    "juportal.be": _source("/home/welkom", "jurisprudence", 1, "jurisprudence arrêt jugement cour tribunal"),
    # 2. Services régionaux et démarches spécialisées.
    "www.leforem.be": _source("/", "region", 2, "Forem Wallonie wallon Liège Namur Hainaut Charleroi"),
    "www.actiris.brussels": _source("/fr/citoyens/", "region", 2, "Actiris Bruxelles bruxellois"),
    "www.vdab.be": _source("/", "region", 2, "VDAB Flandre flamand Antwerpen"),
    "adg.be": _source("/", "region", 2, "ADG germanophone Eupen"),
    "www.reglementdetravail.belgique.be": _source("/", "service", 2, "dépôt déposer règlement"),
    "www.avocats.be": _source("/", "orientation", 2, "avocat barreau"),
    # 3. Points de vue des partenaires sociaux, toujours identifiés dans les extraits.
    "fgtb.be": _source("/", "syndicat", 3, "FGTB socialiste"),
    "www.lacsc.be": _source("/", "syndicat", 3, "CSC chrétien"),
    "www.cgslb.be": _source("/fr", "syndicat", 3, "CGSLB libéral"),
    "www.vbo-feb.be": _source("/fr/", "patronat", 3, "FEB patronat"),
    "www.ucm.be": _source("/", "patronat", 3, "UCM indépendant PME"),
    "www.voka.be": _source("/", "patronat", 3, "Voka"),
    "www.febelgra.be": _source("/fr/mission-de-febelgra", "patronat", 3, "Febelgra imprimerie graphique"),
}
