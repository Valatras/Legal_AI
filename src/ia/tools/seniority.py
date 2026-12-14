"""Calcul calendaire indépendant des règles de droit."""

from calendar import monthrange
from datetime import date, datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool


@tool
def calculate_seniority(start_date: str, end_date: str = "") -> str:
    """Calcule la durée calendaire entre deux dates AAAA-MM-JJ, par défaut jusqu’à aujourd’hui."""
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date) if end_date else datetime.now(ZoneInfo("Europe/Brussels")).date()
    except ValueError:
        return "Date invalide. Demande une date au format AAAA-MM-JJ."
    if end < start:
        return "La date de fin précède le début. Demande une correction."

    # L’anniversaire du 31 tombe le dernier jour des mois plus courts.
    months = (end.year - start.year) * 12 + end.month - start.month
    if end.day < min(start.day, monthrange(end.year, end.month)[1]):
        months -= 1
    year, month = divmod(start.month - 1 + months, 12)
    year += start.year
    month += 1
    anchor = date(year, month, min(start.day, monthrange(year, month)[1]))
    return (f"Durée calendaire du {start} au {end} (fin exclue) : "
            f"{months // 12} an(s), {months % 12} mois, {(end - anchor).days} jour(s). "
            "Ancienneté juridique à vérifier.")
