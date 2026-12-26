"""Tests d'intégration de la vérification de citations dans rag, mcp_server et app."""

import asyncio
import json

import mcp_server
import rag
from schemas import SourceRecuperee


def _src(doc_name="manuel.pdf", page=4, content="Code E02 : bac papier vide."):
    return SourceRecuperee(
        document_id="doc1",
        document_name=doc_name,
        document_version="1.0",
        page_number=page,
        element_id=f"doc1:p{page}:texte:1",
        element_type="texte",
        equipment_type="px200",
        section="3.2 Codes erreur",
        content=content,
        access_group="public",
        elements_ids=[f"doc1:p{page}:texte:1"],
    )


def test_construire_reponse_structuree_json_valide_et_invalide():
    s = _src()
    brut_valide = json.dumps(
        {
            "status": "answered",
            "answer": "Le code E02 correspond au bac papier vide.",
            "citations": [
                {
                    "document_id": "doc1",
                    "document_name": "manuel.pdf",
                    "page_number": 4,
                    "element_id": "doc1:p4:texte:1",
                    "claim": "Code E02 : bac papier vide.",
                }
            ],
            "observations": [],
            "uncertainties": [],
            "clarification_question": None,
            "proposed_action": None,
        }
    )
    res_ok = rag.construire_reponse_structuree(brut_valide, [s])
    assert res_ok.status == "answered"
    assert len(res_ok.citations) == 1
    assert res_ok.citations[0].verified is True

    brut_hallucine = json.dumps(
        {
            "status": "answered",
            "answer": "Le code E99 exige de remplacer le moteur.",
            "citations": [
                {
                    "document_id": "doc_faux",
                    "document_name": "fantome.pdf",
                    "page_number": 42,
                    "element_id": "doc_faux:p42",
                    "claim": "Code E99 moteur.",
                }
            ],
        }
    )
    res_ko = rag.construire_reponse_structuree(brut_hallucine, [s])
    assert res_ko.status == "insufficient_evidence"
    assert res_ko.citations == []
    assert len(res_ko.rejected_citations) == 1


def test_construire_reponse_structuree_texte_libre_et_photo_illisible():
    s = _src()
    res = rag.construire_reponse_structuree(
        "D'après manuel.pdf, page 4, le code E02 indique un bac papier vide.", [s]
    )
    assert res.status == "answered"
    assert len(res.citations) == 1
    assert res.citations[0].page_number == 4

    res_illisible = rag.construire_reponse_structuree(
        "Impossible de lire la photo.",
        [],
        analyse_visuelle={
            "statut": "illisible",
            "description": "",
            "equipement_visible": "non_identifie",
            "a_confirmer": ["Image trop sombre."],
        },
    )
    assert res_illisible.status == "needs_clarification"
    assert res_illisible.clarification_question is not None
    assert "Image trop sombre." in res_illisible.uncertainties


def test_mcp_affiche_observations_incertitudes_et_sources(monkeypatch):
    async def faux_rag(question, photo_reference):
        return {
            "reponse": "Vérifiez le bac papier.",
            "sources": [
                {
                    "source": "manuel.pdf",
                    "page": 4,
                    "type": "figure",
                    "image": "figures/bac.png",
                }
            ],
            "reponse_structuree": {
                "status": "needs_clarification",
                "observations": ["Voyant orange allumé."],
                "uncertainties": ["Plaque signalétique floue."],
                "clarification_question": "Quel est le modèle exact ?",
            },
        }

    monkeypatch.setattr(mcp_server, "repondre_documentation", faux_rag)
    sortie = asyncio.run(mcp_server.rag_multimodal("Voyant orange ?", "photo.png"))
    assert "Observations visuelles (à confirmer)" in sortie
    assert "Voyant orange allumé." in sortie
    assert "Incertitudes / points de vigilance" in sortie
    assert "Plaque signalétique floue." in sortie
    assert "Clarification demandée" in sortie
    assert (
        "Sources consultées :\n- manuel.pdf, page 4, figure : figures/bac.png" in sortie
    )


def test_app_extraire_sources_texte():
    import app

    contenu = (
        "Réponse sourcée.\n\nSources consultées :\n"
        "- manuel.pdf, page 4\n"
        "- manuel.pdf, page 4, figure : figures/bac.png"
    )
    assert app.extraire_sources_texte(contenu) == [
        "manuel.pdf, page 4",
        "manuel.pdf, page 4, figure : figures/bac.png",
    ]
    assert app.extraire_sources_texte("Réponse sans source") == []
