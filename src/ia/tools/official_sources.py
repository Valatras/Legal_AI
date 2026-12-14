"""Recherche par mots-clés dans les liens publics des sites autorisés."""

import re
import unicodedata
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit

import requests
from langchain_core.tools import tool

from ia.config import OFFICIAL_SOURCES
from ia.impact import TRACKER


def allowed(url: str) -> bool:
    """Accepte uniquement les hôtes HTTPS exacts de la liste blanche."""
    try:
        parts = urlsplit(url)
        return parts.scheme == "https" and parts.netloc in OFFICIAL_SOURCES
    except ValueError:
        return False


def download(url: str) -> str:
    """Limite la taille des pages et interdit les redirections hors contrôle."""
    if not allowed(url):
        return ""
    with requests.get(url, timeout=6, allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
            return ""
        data = bytearray()
        for block in response.iter_content(16384):
            data.extend(block)
            if len(data) > 3_000_000:
                return ""
        return data.decode("utf-8", errors="replace")


class Page(HTMLParser):
    """Extrait les liens, paragraphes et cellules sans exécuter le contenu."""

    def __init__(self):
        """Initialise les listes de liens et de blocs de texte."""
        super().__init__()
        self.links = []
        self.blocks = []
        self.tag = None

    def handle_starttag(self, tag, attrs):
        """Repère les liens HTML et les blocs utiles, y compris les loc XML."""
        if tag == "a":
            self.links.append(dict(attrs).get("href") or "")
        if tag in {"p", "h1", "h2", "h3", "td", "th", "loc"}:
            self.tag = tag
            self.text = []

    def handle_data(self, data):
        """Collecte le texte du bloc courant."""
        if self.tag:
            self.text.append(data)

    def handle_endtag(self, tag):
        """Enregistre le bloc une fois ses balises internes parcourues."""
        if tag == self.tag:
            value = " ".join("".join(self.text).split())
            if value:
                (self.links if tag == "loc" else self.blocks).append(value)
            self.tag = None


def keywords(text: str) -> set[str]:
    """Normalise les accents et retire les termes trop généraux."""
    text = unicodedata.normalize("NFKD", unquote(text)).encode("ascii", "ignore").decode()
    return set(re.findall(r"[a-z]{4,}", text.lower())) - {
        "dans", "pour", "avec", "quel", "quels", "quelle", "quelles", "comment",
        "belgique", "belge", "https", "themes", "sont", "plus", "emploi", "travail",
    }


@tool
def search_official_sources(question: str) -> str:
    """Cherche un complément officiel pour une question insuffisamment couverte par le RAG local."""
    words = keywords(question)
    candidates = set()
    if not words:
        return "Aucun mot-clé exploitable."
    # Aucun texte de la demande n’est envoyé aux sites.
    TRACKER.web_used = True
    for host, path in OFFICIAL_SOURCES.items():
        base = f"https://{host}{path}"
        page = Page()
        try:
            page.feed(download(base))
        except requests.RequestException:
            continue
        for link in page.links:
            url = urljoin(base, link).split("#")[0]
            if allowed(url) and words & keywords(urlsplit(url).path):
                candidates.add(url)

    sources = []
    ranked = sorted(candidates, key=lambda u: (-len(words & keywords(urlsplit(u).path)), len(u), u))
    for url in ranked[:3]:
        page = Page()
        try:
            page.feed(download(url))
        except requests.RequestException:
            continue
        if not page.blocks:
            continue
        # Garde un extrait autour du bloc qui contient le plus de mots recherchés.
        scores = [len(words & keywords(block)) for block in page.blocks]
        if max(scores):
            i = scores.index(max(scores))
            excerpt = " ".join(page.blocks[i:i + 8])[:1600]
            sources.append(f"{url}\n{excerpt}")
    return "\n\n".join(sources) or "Aucun complément officiel exploitable. Signale la limite."
