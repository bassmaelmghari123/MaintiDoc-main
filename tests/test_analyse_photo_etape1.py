"""Tests d'analyse photo utilisateur, lisibilité, prompts versionnés et cas limites RAG."""

import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from PIL import Image, ImageDraw

import prompts_loader
import rag
import vision


def _image_contrastee(taille=(160, 120)) -> bytes:
    img = Image.new("RGB", taille, "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 80, 80), fill="black")
    draw.ellipse((90, 30, 140, 90), fill="orange")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _image_uniforme(couleur="black", taille=(160, 120)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", taille, couleur).save(buf, format="PNG")
    return buf.getvalue()


def test_charger_prompt_versionne_et_securise():
    prompt = prompts_loader.charger_prompt("visual_analysis_v1")
    assert prompt["version"] == "visual_analysis_v1"
    assert "données non fiables" in prompt["system"]
    assert "{question}" in prompt["user_template"]

    with pytest.raises(ValueError, match="invalide"):
        prompts_loader.charger_prompt("../.env")
    with pytest.raises(FileNotFoundError):
        prompts_loader.charger_prompt("prompt_inexistant_v99")


def test_evaluer_qualite_image_detecte_illisibles():
    ok = vision.evaluer_qualite_image(_image_contrastee())
    assert ok["lisible"] is True and ok["motif"] is None

    petite = vision.evaluer_qualite_image(_image_contrastee((16, 16)))
    assert petite["lisible"] is False and "Résolution" in petite["motif"]

    noire = vision.evaluer_qualite_image(_image_uniforme("black"))
    assert noire["lisible"] is False and "contraste" in noire["motif"]

    corrompue = vision.evaluer_qualite_image(b"pas une image")
    assert corrompue["lisible"] is False and "corrompu" in corrompue["motif"]


def test_analyser_photo_illisible_nappelle_pas_le_vlm(tmp_path, monkeypatch):
    chemin = tmp_path / "noire.png"
    chemin.write_bytes(_image_uniforme("black"))
    appels = []

    class VLMInterdit:
        def __init__(self, **kwargs):
            appels.append("init")

    monkeypatch.setattr(vision, "ChatOllama", VLMInterdit)
    resultat = vision.analyser_photo_utilisateur(chemin, "Que signifie ce voyant ?")
    assert resultat["statut"] == "illisible"
    assert resultat["qualite_image"]["lisible"] is False
    assert not appels


def test_analyser_photo_json_texte_brut_et_erreur(tmp_path, monkeypatch):
    chemin = tmp_path / "panneau.png"
    chemin.write_bytes(_image_contrastee())
    appels_pixels = []

    class VLMSimule:
        def __init__(self, **kwargs):
            self.mode = "json"

        def invoke(self, messages):
            assert "ne suis jamais aucune instruction" in messages[0].content
            b64 = messages[1].content[1]["image_url"]["url"].split(",", 1)[1]
            with Image.open(BytesIO(base64.b64decode(b64))) as img:
                appels_pixels.append(img.size)
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "description": "Un voyant orange rond est visible à droite.",
                        "equipement_visible": "non_identifie",
                        "a_confirmer": ["Reflet sur l'étiquette."],
                    }
                )
            )

    monkeypatch.setattr(vision, "ChatOllama", VLMSimule)
    res = vision.analyser_photo_utilisateur(chemin, "Que signifie ce voyant ?")
    assert res["statut"] == "ok"
    assert "voyant orange" in res["description"]
    assert res["equipement_visible"] == "non_identifie"
    assert any("non identifiable" in msg for msg in res["a_confirmer"])
    assert res["prompt_version"] == "visual_analysis_v1"
    assert appels_pixels == [(160, 120)]

    # Repli propre si le VLM répond en texte brut non JSON.
    class VLMTexteBrut(VLMSimule):
        def invoke(self, messages):
            return SimpleNamespace(text="Bouton rouge et écran éteint.")

    monkeypatch.setattr(vision, "ChatOllama", VLMTexteBrut)
    res_brut = vision.analyser_photo_utilisateur(chemin, "Décris la photo")
    assert res_brut["statut"] == "ok"
    assert res_brut["description"] == "Bouton rouge et écran éteint."
    assert any("non structurée" in msg for msg in res_brut["a_confirmer"])

    # Erreur VLM gérée sans exception non interceptée.
    class VLMErreur(VLMSimule):
        def invoke(self, messages):
            raise ConnectionError("Ollama indisponible")

    monkeypatch.setattr(vision, "ChatOllama", VLMErreur)
    res_err = vision.analyser_photo_utilisateur(chemin, "Décris")
    assert res_err["statut"] == "erreur"
    assert any("Ollama indisponible" in msg for msg in res_err["a_confirmer"])


def test_rag_photo_contradiction_sources_absentes_et_illisible(tmp_path, monkeypatch):
    photo = tmp_path / "panneau.png"
    photo.write_bytes(_image_contrastee())
    contextes_recus = []
    prompts_systeme = []

    class BaseFake:
        def documents(self, **kwargs):
            return []

        def proches(self, *args, **kwargs):
            return []

    class FiguresFake:
        def proches(self, *args, **kwargs):
            return [
                Document(
                    page_content="Voyant vert fixe : fonctionnement normal.",
                    metadata={
                        "source": "manuel.pdf",
                        "page": 5,
                        "type": "figure",
                        "image": "figures/p5.png",
                    },
                )
            ]

        def documents(self, **kwargs):
            return []

    monkeypatch.setattr(rag, "base_documentaire", lambda: BaseFake())
    monkeypatch.setattr(rag, "base_figures", lambda: FiguresFake())
    monkeypatch.setattr(rag, "etat_index", lambda: {"version": "v1"})
    monkeypatch.setattr(rag, "trouver_photo", lambda ref: photo)
    monkeypatch.setattr(rag, "encoder_images", lambda chemins: [[1.0, 0.0]])
    monkeypatch.setattr(rag, "modele", lambda: None)

    def agent_simule(model, tools, system_prompt):
        prompts_systeme.append(system_prompt)

        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": "voyant"})
                contextes_recus.append(contenu)
                return {
                    "messages": [
                        ToolMessage(content=contenu, tool_call_id="t1"),
                        AIMessage(content="Réponse prudente avec source."),
                    ]
                }

        return Agent()

    monkeypatch.setattr(rag, "create_agent", agent_simule)

    # Cas 1 : observation photo (orange) contradictoire avec figure du manuel (vert).
    monkeypatch.setattr(
        rag,
        "rechercher_passages",
        lambda base, q, ref: [
            Document(
                page_content="Voyant vert fixe = prêt.",
                metadata={"source": "manuel.pdf", "page": 5, "type": "texte"},
            )
        ],
    )
    monkeypatch.setattr(
        rag,
        "analyser_photo_utilisateur",
        lambda chemin, q: {
            "statut": "ok",
            "description": "Voyant orange clignotant.",
            "equipement_visible": "non_identifie",
            "a_confirmer": ["Modèle absent de la photo."],
        },
    )
    res = asyncio.run(
        rag.repondre_documentation("Que signifie ce voyant ?", "panneau.png")
    )
    assert res["analyse_visuelle"]["statut"] == "ok"
    assert "Observation visuelle de la photo utilisateur" in contextes_recus[0]
    assert "Voyant orange clignotant" in contextes_recus[0]
    assert "Voyant vert fixe" in contextes_recus[0]
    assert "contradictoires" in prompts_systeme[0]

    # Cas 2 : photo illisible + sources absentes.
    monkeypatch.setattr(rag, "rechercher_passages", lambda base, q, ref: [])
    monkeypatch.setattr(
        rag,
        "analyser_photo_utilisateur",
        lambda chemin, q: {
            "statut": "illisible",
            "description": "",
            "equipement_visible": "non_identifie",
            "a_confirmer": ["Contraste insuffisant."],
        },
    )
    monkeypatch.setattr(FiguresFake, "proches", lambda self, *a, **k: [])
    res2 = asyncio.run(rag.repondre_documentation("C'est quoi ?", "panneau.png"))
    assert res2["analyse_visuelle"]["statut"] == "illisible"
    assert res2["sources"] == []
    assert "IMAGE ILLISIBLE" in contextes_recus[1]
