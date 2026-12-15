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


def tokens(text: str) -> set[str]:
    """Conserve les sigles courts et rapproche les pluriels simples."""
    text = unicodedata.normalize("NFKD", unquote(text)).encode("ascii", "ignore").decode()
    return {w.removesuffix("s") if len(w) > 4 else w
            for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def keywords(text: str) -> set[str]:
    """Normalise les accents et retire les termes trop généraux."""
    return tokens("""
        dans pour avec quel quels quelle quelles comment
        belgique belge https themes sont plus emploi travail
        une les des que mon est sur par mes aux qui ces son
    """)


def select_hosts(question: str) -> list[str]:
    """Réserve une place institutionnelle et limite la recherche à trois domaines."""
    words = tokens(question)
    scores = {host: len(words & tokens(" ".join(info["topics"])))
              for host, info in OFFICIAL_SOURCES.items()}
    ranked = sorted(scores, key=lambda h: (-scores[h], OFFICIAL_SOURCES[h]["priority"]))
    primary = [h for h in ranked if OFFICIAL_SOURCES[h]["priority"] == 1]
    selected = [primary[0]]
    # Un seul partenaire social, uniquement si son thème est demandé.
    for level in (2, 3):
        matches = [h for h in ranked if scores[h] and OFFICIAL_SOURCES[h]["priority"] == level]
        selected.extend(matches[:1])
    selected.extend(h for h in primary[1:] if scores[h])
    if len(selected) == 1:
        selected.append(primary[1])
    return selected[:3]


@tool
def search_official_sources(question: str) -> str:
    """Complète le RAG avec des sources autorisées, classées par niveau."""
    words = keywords(question)
    if not words:
        return "Aucun mot-clé exploitable."
    TRACKER.web_used = True
    candidates = set()
    pages = {}
    # Les mots de la demande restent locaux. On ne suit que les liens du même hôte.
    for host in select_hosts(question):
        base = f"https://{host}{OFFICIAL_SOURCES[host]['path']}"
        page = Page()
        try:
            page.feed(download(base))
        except requests.RequestException:
            continue
        if page.blocks:
            pages[base] = page
        for link in page.links:
            url = urljoin(base, link).split("#")[0]
            if (allowed(url) and urlsplit(url).netloc == host and url != base
                    and words & keywords(urlsplit(url).path)):
                candidates.add(url)

    def rank(url):
        """Privilégie les liens dont le chemin reprend la question."""
        return (-len(words & keywords(urlsplit(url).path)), len(url), url)

    # Une page par domaine avant de compléter le budget de trois pages.
    ranked = sorted(candidates, key=rank)
    first = {}
    for url in ranked:
        first.setdefault(urlsplit(url).netloc, url)
    for url in list(dict.fromkeys([*first.values(), *ranked]))[:3]:
        page = Page()
        try:
            page.feed(download(url))
        except requests.RequestException:
            continue
        if page.blocks:
            pages[url] = page

    # Les pages d’entrée thématiques peuvent déjà contenir la réponse.
    results = []
    for url, page in pages.items():
        scores = [len(words & keywords(block)) for block in page.blocks]
        if not max(scores):
            continue
        i = scores.index(max(scores))
        info = OFFICIAL_SOURCES[urlsplit(url).netloc]
        excerpt = " ".join(page.blocks[i:i + 8])[:1600]
        label = f"Niveau {info['priority']} · {info['category']}"
        results.append((info["priority"], -max(scores), f"{url}\n[{label}] {excerpt}"))
    return "\n\n".join(row[2] for row in sorted(results)[:3]) or (
        "Aucun complément exploitable. Signale la limite."
    )
