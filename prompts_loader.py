"""Chargement sécurisé des prompts versionnés stockés dans ``prompts/``."""

from functools import cache
from pathlib import Path
from typing import Any

import yaml

DOSSIER_PROMPTS = Path(__file__).resolve().parent / "prompts"


@cache
def charger_prompt(nom: str) -> dict[str, Any]:
    """Charger un fichier YAML de prompt depuis ``prompts/`` sans sortie de dossier."""
    nom_propre = nom.removesuffix(".yaml")
    if "/" in nom_propre or "\\" in nom_propre or ".." in nom_propre:
        raise ValueError(f"Nom de prompt invalide : {nom}")
    chemin = (DOSSIER_PROMPTS / f"{nom_propre}.yaml").resolve()
    if not chemin.is_relative_to(DOSSIER_PROMPTS.resolve()) or not chemin.is_file():
        raise FileNotFoundError(f"Prompt introuvable : {nom_propre}.yaml")
    donnees = yaml.safe_load(chemin.read_text(encoding="utf-8"))
    if not isinstance(donnees, dict) or not donnees.get("system"):
        raise ValueError(f"Format de prompt invalide : {chemin.name}")
    donnees.setdefault("version", nom_propre)
    return donnees
