"""Rendu HTML (Jinja2) et conversion PDF (WeasyPrint si disponible, sinon xhtml2pdf)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from app.domain import SEVERITY_COLORS_HEX, SEVERITY_LABELS_FR, label_fr
from app.logging_utils import get_logger

logger = get_logger("reports")

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class ReportError(RuntimeError):
    pass


def _environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "j2"]),  # contenu VLM/RAG non fiable : échappé
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["label_fr"] = label_fr
    env.filters["severity_fr"] = lambda s: SEVERITY_LABELS_FR.get(s or "", "non classée")
    env.filters["severity_color"] = lambda s: SEVERITY_COLORS_HEX.get(s or "", "#9e9e9e")
    return env


def image_data_uri(path: str | Path | None) -> str | None:
    if not path or not Path(path).is_file():
        return None
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def render_html(context: dict[str, Any], template: str = "report.html.j2") -> str:
    return _environment().get_template(template).render(**context)


def html_to_pdf(html: str, output_path: Path) -> str:
    """Écrit le PDF et retourne le moteur utilisé."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from weasyprint import HTML  # nécessite Pango (Linux/Docker)

        HTML(string=html).write_pdf(str(output_path))
        return "weasyprint"
    except Exception as exc:  # ImportError ou bibliothèques système absentes (Windows)
        logger.debug("weasyprint indisponible", extra={"data": {"reason": type(exc).__name__}})

    from xhtml2pdf import pisa

    with open(output_path, "wb") as handle:
        result = pisa.CreatePDF(src=html, dest=handle, encoding="utf-8")
    if result.err:
        raise ReportError("Échec de la génération du PDF")
    return "xhtml2pdf"
