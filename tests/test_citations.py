"""Tests de validation Pydantic, validité technique et soutien factuel des citations."""

import prompts_loader
from schemas import Citation, ReponseMaintiDoc, SourceRecuperee, source_depuis_metadata
from verification import (
    formater_citations_texte,
    verifier_reponse,
    verifier_soutien_llm,
)


def _source(
    doc_id="doc1",
    doc_name="manuel_px200.pdf",
    page=4,
    element_id="doc1:p4:texte:1",
    content="Le code E02 indique que le bac papier est vide. Ajouter du papier.",
    element_type="texte",
    section="3.2 Codes erreur",
    access_group="public",
    image_path=None,
) -> SourceRecuperee:
    return SourceRecuperee(
        document_id=doc_id,
        document_name=doc_name,
        document_version="1.0",
        page_number=page,
        element_id=element_id,
        element_type=element_type,
        equipment_type="px200",
        section=section,
        content=content,
        image_path=image_path,
        access_group=access_group,
        elements_ids=[element_id],
    )


def test_prompts_etape2_charges():
    p_answer = prompts_loader.charger_prompt("answer_v1")
    p_check = prompts_loader.charger_prompt("evidence_check_v1")
    assert p_answer["version"] == "answer_v1"
    assert "insufficient_evidence" in p_answer["system"]
    assert p_check["version"] == "evidence_check_v1"
    assert "supported" in p_check["system"]


def test_citations_valides_multi_sources():
    s1 = _source()
    s2 = _source(
        page=5,
        element_id="doc1:p5:figure:1",
        element_type="figure",
        content="Figure du bac papier avant avec flèche de chargement.",
        image_path="figures/doc1/page_5_figure_1.png",
    )
    reponse = ReponseMaintiDoc(
        status="answered",
        answer="Le code E02 signifie bac papier vide ; chargez le bac avant.",
        citations=[
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=4,
                element_id="doc1:p4:texte:1",
                claim="Le code E02 indique un bac papier vide.",
            ),
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=5,
                element_id="doc1:p5:figure:1",
                element_type="figure",
                claim="Chargement du bac papier avant.",
            ),
        ],
    )
    verifiee = verifier_reponse(reponse, [s1, s2])
    assert verifiee.status == "answered"
    assert len(verifiee.citations) == 2
    assert all(c.verified for c in verifiee.citations)
    assert verifiee.rejected_citations == []
    rendu = formater_citations_texte(verifiee)
    assert "Sources consultées :" in rendu
    assert "figures/doc1/page_5_figure_1.png" in rendu


def test_page_document_et_element_inexistants_rejetes():
    s1 = _source()
    reponse = ReponseMaintiDoc(
        status="answered",
        answer="Réponse avec références inventées.",
        citations=[
            Citation(
                document_id="doc_faux",
                document_name="inconnu.pdf",
                page_number=1,
                element_id="x:p1:texte:1",
                claim="Code E02.",
            ),
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=99,
                element_id="doc1:p99:texte:1",
                claim="Code E02.",
            ),
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=4,
                element_id="doc1:p4:texte:999",
                claim="Code E02.",
            ),
        ],
    )
    verifiee = verifier_reponse(reponse, [s1])
    assert verifiee.status == "insufficient_evidence"
    assert verifiee.citations == []
    assert len(verifiee.rejected_citations) == 3
    motifs = " ".join(r["motif"] for r in verifiee.rejected_citations)
    assert "Document inexistant" in motifs
    assert "Page 99 absente" in motifs
    assert "introuvable" in motifs


def test_citation_valide_techniquement_mais_ne_soutenant_pas_affirmation():
    s1 = _source(
        content="Le code E02 indique que le bac papier est vide. Pression 5 bar."
    )
    reponse = ReponseMaintiDoc(
        status="answered",
        answer="Le code E09 nécessite un remplacement de pompe à 12 bar.",
        citations=[
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=4,
                element_id="doc1:p4:texte:1",
                claim="Le code E09 impose une pression de 12 bar.",
            )
        ],
    )
    verifiee = verifier_reponse(reponse, [s1])
    assert verifiee.status == "insufficient_evidence"
    assert verifiee.citations == []
    assert verifiee.rejected_citations[0]["etape"] == "soutien"
    assert "e09" in verifiee.rejected_citations[0]["motif"].lower()

    # Vérifie aussi le rejet quand le recouvrement lexical est insuffisant.
    reponse_hs = ReponseMaintiDoc(
        status="answered",
        answer="Remplacer la carte réseau sans fil.",
        citations=[
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=4,
                element_id="doc1:p4:texte:1",
                claim="Remplacer la carte réseau sans fil.",
            )
        ],
    )
    verifiee_hs = verifier_reponse(reponse_hs, [s1])
    assert verifiee_hs.status == "insufficient_evidence"
    assert verifiee_hs.rejected_citations[0]["etape"] == "soutien"


def test_melange_citation_valide_et_invalide_et_hook_llm():
    s1 = _source()
    reponse = ReponseMaintiDoc(
        status="answered",
        answer="Le code E02 signifie bac papier vide.",
        citations=[
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=4,
                element_id="doc1:p4:texte:1",
                claim="Code E02 : bac papier vide.",
            ),
            Citation(
                document_id="faux",
                document_name="hallucine.pdf",
                page_number=12,
                element_id="faux:1",
                claim="Information inventée.",
            ),
        ],
    )
    verifiee = verifier_reponse(reponse, [s1])
    assert verifiee.status == "answered"
    assert len(verifiee.citations) == 1
    assert len(verifiee.rejected_citations) == 1
    assert any("non vérifiée" in u for u in verifiee.uncertainties)

    # Hook LLM via evidence_check_v1 (réponse valide puis repli déterministe sur JSON cassé).
    ok, motif = verifier_soutien_llm(
        "Code E02 : bac vide",
        s1,
        lambda sys_p, usr_p: '{"supported": false, "reason": "Extrait partiel"}',
    )
    assert ok is False and motif == "Extrait partiel"

    ok_repli, _ = verifier_soutien_llm(
        "Le code E02 indique que le bac papier est vide.",
        s1,
        lambda sys_p, usr_p: "réponse non JSON",
    )
    assert ok_repli is True


def test_acces_refuse_sans_source_et_clarification():
    prive = _source(access_group="admin_only")
    reponse = ReponseMaintiDoc(
        status="answered",
        answer="Procédure interne E02 : bac papier vide.",
        citations=[
            Citation(
                document_id="doc1",
                document_name="manuel_px200.pdf",
                page_number=4,
                element_id="doc1:p4:texte:1",
                claim="Code E02 : bac papier vide.",
            )
        ],
    )
    refusee = verifier_reponse(reponse, [prive], access_groups=["public"])
    assert refusee.status == "access_denied"
    assert refusee.citations == []

    # Réponse sans aucune source -> insufficient_evidence.
    sans_source = verifier_reponse(
        ReponseMaintiDoc(status="answered", answer="Oui, il faut démonter le moteur."),
        [],
    )
    assert sans_source.status == "insufficient_evidence"

    # Besoin de clarification / contradiction préservé.
    clarif = verifier_reponse(
        ReponseMaintiDoc(
            status="needs_clarification",
            answer="Deux modèles possibles sont en contradiction dans les sources.",
            uncertainties=["Manuel A indique voyant vert, manuel B indique orange."],
            clarification_question="Pouvez-vous photographier la plaque signalétique ?",
        ),
        [],
    )
    assert clarif.status == "needs_clarification"
    assert clarif.clarification_question is not None


def test_source_depuis_metadata_legacy():
    source = source_depuis_metadata(
        {"source": "ancien.pdf", "page": 2, "type": "figure", "image": "figures/a.png"},
        content="Description de la figure",
    )
    assert source.document_name == "ancien.pdf"
    assert source.page_number == 2
    assert source.element_id == "figures/a.png"
    assert source.access_group == "public"
