"""Affichage des réponses sans HTML brut ni chargement d’images externes."""

from markdown_it import MarkdownIt

markdown = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table").disable("image")
markdown.validateLink = lambda url: url.lower().startswith(("https://", "http://"))


def render_answer(text: str) -> str:
    """Rend le Markdown à la lecture, sans modifier la mémoire ni SQLite."""
    tokens = markdown.parse(text)
    for token in tokens:
        for part in token.children or []:
            if part.type == "link_open":
                part.attrSet("target", "_blank")
                part.attrSet("rel", "noopener noreferrer")
    return markdown.renderer.render(tokens, markdown.options, {})
