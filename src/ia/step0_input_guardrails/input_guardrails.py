"""Contrôles locaux avant l’Intake : gratuits, sans appel au modèle.

La décision de sécurité (hors-sujet, injection, fraude, données personnelles) est prise ensuite par
le guardrail choisi dans config.py (src/ia/step1_intake/guardrails/).
"""

import re
import unicodedata

MAX_LENGTH = 4000

# Le nom est inséré dans le prompt système de l’Intake : on limite son format.
USERNAME = re.compile(r"[\w. ’'-]{1,64}")


def local_problem(text: str) -> str | None:
    """Le message à afficher si la saisie est refusée avant tout appel, sinon None."""
    if len(text) > MAX_LENGTH:
        return f"Merci de limiter votre message à {MAX_LENGTH} caractères."
    return None


def valid_username(name: str) -> bool:
    """Un nom ou un pseudonyme de 64 caractères maximum (lettres, chiffres, espace, . ’ ' -)."""
    return bool(USERNAME.fullmatch(unicodedata.normalize("NFKC", name)))
