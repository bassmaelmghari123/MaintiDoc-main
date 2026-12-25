"""Helpers de métadonnées documentaires, déduplication et identifiants stables."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

RE_SUFFIXE_HASH = re.compile(r"_[0-9a-f]{12}$", re.IGNORECASE)
RE_MODELE_EQUIPEMENT = re.compile(
    r"\b([a-z]{1,6}[-_]?\d{2,5}[a-z0-9]*)\b", re.IGNORECASE
)
RE_TITRE_SECTION = re.compile(
    r"^(?:chapitre|section|annexe|partie)\s+[\divxlcdm]+[\s.:–-].{1,100}$"
    r"|^\d+(?:\.\d+){0,3}\s+[A-ZÀ-ÖØ-Þ].{1,100}$",
    re.IGNORECASE,
)


def calculer_document_id(contenu: bytes) -> str:
    """Calculer l'identifiant stable (SHA-256 tronqué à 12 car.) d'un document."""
    return hashlib.sha256(contenu).hexdigest()[:12]


def nom_dossier_figures(stem: str, document_id: str) -> str:
    """Construire le nom de dossier des figures sans dupliquer l'empreinte."""
    if stem.lower().endswith(f"_{document_id.lower()}"):
        return stem
    return f"{stem}_{document_id}"


def groupe_acces_defaut() -> str:
    """Retourner le groupe d'accès appliqué par défaut aux documents importés."""
    return (os.getenv("DEFAULT_ACCESS_GROUP") or "public").strip() or "public"


def charger_registre_acces(dossier_manuels: Path) -> dict[str, dict[str, Any]]:
    """Charger le fichier optionnel ``metadata.json`` de ``data/manuels/``."""
    fichier = dossier_manuels / "metadata.json"
    if not fichier.is_file():
        return {}
    try:
        donnees = json.loads(fichier.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return donnees if isinstance(donnees, dict) else {}


def extraire_type_equipement(nom_fichier: str) -> str:
    """Détecter prudemment une référence modèle depuis le nom du fichier PDF.

    Le suffixe d'empreinte SHA-256 (``_<12 hex>``) est retiré avant détection.
    Retourne ``"non_specifie"`` si aucun identifiant fiable n'apparaît.
    """
    stem = Path(nom_fichier).stem
    stem = RE_SUFFIXE_HASH.sub("", stem)
    # Écarter les tokens purement numériques comme une année ou une version v2.
    for correspondance in RE_MODELE_EQUIPEMENT.finditer(stem.replace("_", " ")):
        candidat = correspondance.group(1).lower().replace("-", "")
        if candidat.startswith("v") and candidat[1:].isdigit() and len(candidat) <= 3:
            continue
        return candidat
    return "non_specifie"


def detecter_section(texte: str) -> str:
    """Identifier un titre de section apparent dans une page PDF (heuristique)."""
    derniere = ""
    for ligne in texte.splitlines():
        propre = " ".join(ligne.split()).strip()
        if not propre or len(propre) > 120 or "....." in propre:
            continue
        if RE_TITRE_SECTION.match(propre):
            derniere = propre
    return derniere


def resoudre_metadonnees_document(
    pdf: Path,
    document_id: str,
    registre: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Résoudre version, équipement et groupe d'accès d'un document PDF."""
    entree: dict[str, Any] = {}
    if registre:
        entree = registre.get(pdf.name) or registre.get(document_id) or {}
    if not isinstance(entree, dict):
        entree = {}
    equipment_type = str(
        entree.get("equipment_type") or extraire_type_equipement(pdf.name)
    ).strip()
    access_group = str(entree.get("access_group") or groupe_acces_defaut()).strip()
    document_version = str(entree.get("document_version") or document_id).strip()
    return {
        "document_id": document_id,
        "document_name": pdf.name,
        "document_version": document_version,
        "equipment_type": equipment_type or "non_specifie",
        "access_group": access_group or "public",
    }


def construire_element_id(
    document_id: str, page_number: int, element_type: str, index: int
) -> str:
    """Construire un identifiant déterministe et traçable pour chaque élément."""
    return f"{document_id}:p{page_number}:{element_type}:{index}"


def dedupliquer_pdfs(pdfs: list[Path]) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """Écarter les PDF au contenu strictement identique (SHA-256).

    Retourne ``(uniques, doublons)`` où chaque entrée de ``doublons`` est
    ``(chemin_ignore, chemin_retenu)``.
    """
    vus: dict[str, Path] = {}
    uniques: list[Path] = []
    doublons: list[tuple[Path, Path]] = []
    for pdf in pdfs:
        empreinte = calculer_document_id(pdf.read_bytes())
        if empreinte in vus:
            doublons.append((pdf, vus[empreinte]))
            continue
        vus[empreinte] = pdf
        uniques.append(pdf)
    return uniques, doublons


def enrichir_metadonnees_base(
    metadata_doc: dict[str, str],
    *,
    page_number: int,
    element_type: str,
    element_id: str,
    section: str = "",
    extraction: str = "natif",
    ocr_statut: str | None = None,
    type_legacy: str | None = None,
) -> dict[str, Any]:
    """Assembler les métadonnées canoniques en préservant les clés existantes."""
    meta: dict[str, Any] = {
        "source": metadata_doc["document_name"],
        "page": page_number,
        "type": type_legacy or element_type,
        **metadata_doc,
        "page_number": page_number,
        "element_id": element_id,
        "element_type": element_type,
        "section": section,
        "extraction": extraction,
    }
    if ocr_statut is not None:
        meta["ocr_statut"] = ocr_statut
    return meta
