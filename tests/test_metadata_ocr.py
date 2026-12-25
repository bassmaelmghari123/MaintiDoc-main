"""Tests des métadonnées documentaires, déduplication et repli OCR local."""

import json

import pymupdf
from PIL import Image

import metadata_docs
import ocr


def test_calculer_document_id_et_nom_dossier_sans_double_hash():
    doc_id = metadata_docs.calculer_document_id(b"contenu pdf identique")
    assert len(doc_id) == 12
    assert metadata_docs.calculer_document_id(b"contenu pdf identique") == doc_id
    assert metadata_docs.calculer_document_id(b"autre contenu") != doc_id
    assert metadata_docs.nom_dossier_figures("manuel", doc_id) == f"manuel_{doc_id}"
    assert (
        metadata_docs.nom_dossier_figures(f"manuel_{doc_id}", doc_id)
        == f"manuel_{doc_id}"
    )


def test_extraire_type_equipement_ignore_suffixe_hash_et_version():
    assert metadata_docs.extraire_type_equipement("epson_et-2850_guide.pdf") == "et2850"
    assert (
        metadata_docs.extraire_type_equipement("manuel_px200_c016d77b2485.pdf")
        == "px200"
    )
    assert (
        metadata_docs.extraire_type_equipement("rapport_assistant_c016d77b2485.pdf")
        == "non_specifie"
    )
    assert (
        metadata_docs.extraire_type_equipement("guide_v2_c016d77b2485.pdf")
        == "non_specifie"
    )


def test_detecter_section_filtre_sommaire_et_garde_titres():
    texte = (
        "1.2 Maintenance................24\n"
        "Chapitre 3 : Remplacement de la courroie\n"
        "Desserrez les deux vis latérales.\n"
        "3.1 Contrôle de tension\n"
    )
    assert metadata_docs.detecter_section(texte) == "3.1 Contrôle de tension"
    assert metadata_docs.detecter_section("Simple paragraphe sans titre.") == ""


def test_registre_acces_et_resolution_metadonnees(tmp_path):
    pdf = tmp_path / "manuel_px200.pdf"
    pdf.write_bytes(b"pdf-test")
    doc_id = metadata_docs.calculer_document_id(b"pdf-test")

    meta_defaut = metadata_docs.resoudre_metadonnees_document(pdf, doc_id, {})
    assert meta_defaut == {
        "document_id": doc_id,
        "document_name": "manuel_px200.pdf",
        "document_version": doc_id,
        "equipment_type": "px200",
        "access_group": "public",
    }

    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                doc_id: {
                    "equipment_type": "PX-200",
                    "access_group": "maintenance_n2",
                    "document_version": "2.1",
                }
            }
        ),
        encoding="utf-8",
    )
    registre = metadata_docs.charger_registre_acces(tmp_path)
    meta = metadata_docs.resoudre_metadonnees_document(pdf, doc_id, registre)
    assert meta["equipment_type"] == "PX-200"
    assert meta["access_group"] == "maintenance_n2"
    assert meta["document_version"] == "2.1"

    (tmp_path / "metadata.json").write_text("{json invalide", encoding="utf-8")
    assert metadata_docs.charger_registre_acces(tmp_path) == {}


def test_dedupliquer_pdfs_ecarte_copies_identiques(tmp_path):
    pdf1 = tmp_path / "a_manuel.pdf"
    pdf2 = tmp_path / "b_copie.pdf"
    pdf3 = tmp_path / "c_autre.pdf"
    pdf1.write_bytes(b"identique")
    pdf2.write_bytes(b"identique")
    pdf3.write_bytes(b"different")

    uniques, doublons = metadata_docs.dedupliquer_pdfs([pdf1, pdf2, pdf3])
    assert uniques == [pdf1, pdf3]
    assert doublons == [(pdf2, pdf1)]


def test_enrichir_metadonnees_base_preserve_cles_existantes():
    meta_doc = {
        "document_id": "abc123def456",
        "document_name": "manuel.pdf",
        "document_version": "1.0",
        "equipment_type": "px200",
        "access_group": "public",
    }
    element_id = metadata_docs.construire_element_id("abc123def456", 4, "texte", 1)
    meta = metadata_docs.enrichir_metadonnees_base(
        meta_doc,
        page_number=4,
        element_type="texte",
        element_id=element_id,
        section="2.1 Dépannage",
        extraction="ocr",
        ocr_statut="ok",
    )
    assert meta["source"] == "manuel.pdf"
    assert meta["page"] == 4
    assert meta["page_number"] == 4
    assert meta["type"] == "texte"
    assert meta["element_type"] == "texte"
    assert meta["element_id"] == "abc123def456:p4:texte:1"
    assert meta["section"] == "2.1 Dépannage"
    assert meta["extraction"] == "ocr"
    assert meta["ocr_statut"] == "ok"


def test_ocr_detection_et_repli_sur_page_scannee(tmp_path, monkeypatch):
    assert ocr.est_page_scannee("", 1) is True
    assert ocr.est_page_scannee("Texte suffisamment long pour être natif.", 1) is False
    assert ocr.est_page_scannee("", 0) is False

    img = tmp_path / "scan.png"
    Image.new("RGB", (120, 60), "white").save(img)
    pdf_path = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=120)
        page.insert_image(pymupdf.Rect(10, 10, 190, 110), filename=str(img))
        pdf.save(pdf_path)

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[0]
        texte, statut = ocr.extraire_texte_ocr(
            page, ocr_fn=lambda data: "Code E02 : bourrage" if data else ""
        )
        assert (texte, statut) == ("Code E02 : bourrage", "ok")

        texte_vide, statut_vide = ocr.extraire_texte_ocr(page, ocr_fn=lambda _: "   ")
        assert (texte_vide, statut_vide) == ("", "vide")

        def erreur_ocr(_):
            raise RuntimeError("OCR HS")

        texte_err, statut_err = ocr.extraire_texte_ocr(page, ocr_fn=erreur_ocr)
        assert (texte_err, statut_err) == ("", "erreur")

        monkeypatch.setattr(ocr, "_ocr_rapidocr", lambda _: None)
        monkeypatch.setattr(ocr, "_ocr_pytesseract", lambda _: None)
        texte_indisp, statut_indisp = ocr.extraire_texte_ocr(page)
        assert (texte_indisp, statut_indisp) == ("", "indisponible")
