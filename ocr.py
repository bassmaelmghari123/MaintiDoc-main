"""Repli OCR local optionnel pour les pages PDF scannées sans texte extractible."""

from collections.abc import Callable
from io import BytesIO
from typing import Any

from PIL import Image

SEUIL_TEXTE_MIN = 20
FonctionOCR = Callable[[bytes], str]


def est_page_scannee(texte: str, nb_images: int) -> bool:
    """Détecter une page contenant des images mais trop peu de texte natif."""
    return nb_images > 0 and len(texte.strip()) < SEUIL_TEXTE_MIN


def _ocr_rapidocr(image_bytes: bytes) -> str | None:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    moteur = RapidOCR()
    resultat, _ = moteur(image_bytes)
    if not resultat:
        return ""
    return "\n".join(
        ligne[1].strip() for ligne in resultat if len(ligne) > 1 and ligne[1].strip()
    )


def _ocr_pytesseract(image_bytes: bytes) -> str | None:
    try:
        import pytesseract
    except ImportError:
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            return pytesseract.image_to_string(image, lang="fra+eng").strip()
    except Exception:
        return None


def moteur_ocr_disponible() -> str | None:
    """Retourner le nom du moteur OCR local disponible, ou None."""
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return "rapidocr"
    except ImportError:
        pass
    try:
        import shutil

        import pytesseract  # noqa: F401

        if shutil.which("tesseract"):
            return "pytesseract"
    except ImportError:
        pass
    return None


def extraire_texte_ocr(
    page: Any,
    *,
    dpi: int = 200,
    ocr_fn: FonctionOCR | None = None,
) -> tuple[str, str]:
    """Exécuter un OCR local sur une page PyMuPDF si un moteur est disponible.

    Retourne ``(texte_extrait, statut)`` où ``statut`` vaut :
    - ``"ok"`` : OCR exécuté avec du texte récupéré ;
    - ``"vide"`` : OCR exécuté mais aucun texte lisible détecté ;
    - ``"indisponible"`` : aucun moteur OCR local installé ;
    - ``"erreur"`` : échec lors du rendu ou de l'appel OCR.
    """
    try:
        pixmap = page.get_pixmap(dpi=dpi, alpha=False)
        image_bytes = pixmap.tobytes("png")
    except Exception:
        return "", "erreur"

    if ocr_fn is not None:
        try:
            texte = (ocr_fn(image_bytes) or "").strip()
        except Exception:
            return "", "erreur"
        return texte, ("ok" if texte else "vide")

    for moteur in (_ocr_rapidocr, _ocr_pytesseract):
        texte = moteur(image_bytes)
        if texte is not None:
            texte = texte.strip()
            return texte, ("ok" if texte else "vide")

    return "", "indisponible"
