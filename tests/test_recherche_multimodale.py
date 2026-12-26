"""Tests de la recherche hybride RRF, reranking, métadonnées et CLIP texte->image."""

import sys

import pytest
from langchain_core.documents import Document

import recherche
import vision


def doc(
    texte: str,
    *,
    source: str = "manuel.pdf",
    page: int = 1,
    element_type: str = "texte",
    element_id: str | None = None,
    section: str = "",
    equipment_type: str = "px200",
    access_group: str = "public",
    document_id: str = "abc123def456",
) -> Document:
    return Document(
        page_content=texte,
        metadata={
            "source": source,
            "page": page,
            "page_number": page,
            "type": element_type,
            "element_type": element_type,
            "element_id": element_id or f"{document_id}:p{page}:{element_type}:1",
            "document_id": document_id,
            "document_name": source,
            "document_version": "1.0",
            "section": section,
            "equipment_type": equipment_type,
            "access_group": access_group,
        },
    )


class BaseMemoire:
    def __init__(
        self, docs: list[Document], proches_docs: list[Document] | None = None
    ):
        self.docs = docs
        self.proches_docs = proches_docs if proches_docs is not None else docs
        self.filtres_recus: list[dict] = []

    def documents(
        self, version=None, criteres=None, access_groups=None, equipment_type=None
    ):
        self.filtres_recus.append(
            {"access_groups": access_groups, "equipment_type": equipment_type}
        )
        return [
            d
            for d in self.docs
            if (not access_groups or d.metadata.get("access_group") in access_groups)
            and (
                not equipment_type or d.metadata.get("equipment_type") == equipment_type
            )
            and all(d.metadata.get(k) == v for k, v in (criteres or {}).items())
        ]

    def proches(
        self, vecteur, nombre=6, sources=None, access_groups=None, equipment_type=None
    ):
        self.filtres_recus.append(
            {
                "vecteur": vecteur,
                "sources": sources,
                "access_groups": access_groups,
                "equipment_type": equipment_type,
            }
        )
        return [
            d
            for d in self.proches_docs
            if (not sources or d.metadata.get("source") in sources)
            and (not access_groups or d.metadata.get("access_group") in access_groups)
            and (
                not equipment_type or d.metadata.get("equipment_type") == equipment_type
            )
        ][:nombre]


def test_fusionner_rrf_combine_deduplique_et_pondere():
    d1 = doc("Page 1", page=1)
    d2 = doc("Page 2", page=2)
    d3 = doc("Page 3", page=3)

    # d2 est 2e dans la 1re liste et 1re dans la 2e -> doit passer devant d1 et d3.
    fusion = recherche.fusionner_rrf([[d1, d2, d1], [d2, d3]], k=60)
    assert [d.metadata["page"] for d in fusion] == [2, 1, 3]
    assert fusion[0].metadata["rrf_score"] > fusion[1].metadata["rrf_score"] > 0

    # Pondération explicite privilégiant la 2e liste.
    fusion_poids = recherche.fusionner_rrf([[d1, d2], [d3]], k=60, poids=[0.1, 2.0])
    assert fusion_poids[0].metadata["page"] == 3

    with pytest.raises(ValueError, match="poids"):
        recherche.fusionner_rrf([[d1], [d2]], poids=[1.0])


def test_reranker_passages_par_defaut_et_hook_personnalise():
    c1 = doc("Vérification générale du capot.", page=1)
    c1.metadata["rrf_score"] = 0.016
    c2 = doc("Code E02 : bac papier vide.", page=2, section="Codes erreur")
    c2.metadata["rrf_score"] = 0.015

    # Sans hook : le code exact E02 doit remonter le passage c2.
    reclasses = recherche.reranker_passages("Que signifie le code E02 ?", [c1, c2])
    assert reclasses[0].metadata["page"] == 2

    # Avec hook externe (futur reranker fine-tuné) : ordre imposé par le hook.
    reclasses_custom = recherche.reranker_passages(
        "test", [c1, c2], reranker_fn=lambda q, docs: list(reversed(docs))
    )
    assert [d.metadata["page"] for d in reclasses_custom] == [2, 1]


def test_rechercher_passages_preserve_metadonnees_et_filtre_acces(monkeypatch):
    class FakeEmb:
        def get_query_embedding(self, q):
            return [0.1, 0.2]

    monkeypatch.setattr(recherche, "embeddings", lambda: FakeEmb())
    docs = [
        doc(
            "Procédure de purge du filtre.",
            page=4,
            element_type="texte",
            element_id="doc1:p4:texte:1",
            section="2.1 Purge",
            access_group="public",
        ),
        doc(
            "Tableau : E02 | Ajouter du papier",
            page=4,
            element_type="tableau",
            element_id="doc1:p4:tableau:101",
            section="2.1 Purge",
            access_group="public",
        ),
        doc(
            "Procédure interne confidentielle E02.",
            page=9,
            element_type="texte",
            element_id="doc1:p9:texte:1",
            access_group="admin_only",
        ),
    ]
    base = BaseMemoire(docs)
    resultats = recherche.rechercher_passages(
        base, "E02 filtre", access_groups=["public"], equipment_type="px200"
    )
    assert resultats
    pages = {d.metadata["page"] for d in resultats}
    assert 4 in pages and 9 not in pages
    p4 = next(d for d in resultats if d.metadata["page"] == 4)
    assert p4.metadata["document_id"] == "abc123def456"
    assert p4.metadata["section"] == "2.1 Purge"
    assert p4.metadata["access_group"] == "public"
    assert p4.metadata["equipment_type"] == "px200"
    assert set(p4.metadata["types_presents"]) == {"texte", "tableau"}
    assert set(p4.metadata["elements_ids"]) == {
        "doc1:p4:texte:1",
        "doc1:p4:tableau:101",
    }
    assert "rrf_score" in p4.metadata


def test_rechercher_figures_texte_et_repli_si_clip_indisponible(monkeypatch):
    fig = doc(
        "Schéma de l'architecture Transformer",
        page=3,
        element_type="figure",
        source="attention.pdf",
    )
    fig.metadata["image"] = "figures/transformer.png"
    base_fig = BaseMemoire([fig])

    monkeypatch.setattr(recherche, "encoder_textes", lambda textes: [[0.5, 0.5]])
    trouvees = recherche.rechercher_figures_texte(
        base_fig,
        "architecture Transformer",
        nombre=2,
        access_groups=["public"],
    )
    assert len(trouvees) == 1
    assert trouvees[0].metadata["image"] == "figures/transformer.png"
    assert base_fig.filtres_recus[0]["vecteur"] == [0.5, 0.5]
    assert base_fig.filtres_recus[0]["access_groups"] == ["public"]

    def echec_clip(_):
        raise ModuleNotFoundError("open_clip")

    monkeypatch.setattr(recherche, "encoder_textes", echec_clip)
    assert recherche.rechercher_figures_texte(base_fig, "architecture") == []


def test_vision_encoder_textes_normalise(monkeypatch):
    class FakeTensor:
        def __init__(self, vals):
            self.vals = vals

        def cpu(self):
            return self

        def tolist(self):
            return self.vals

    class FakeModele:
        def encode_text(self, tokens, normalize=False):
            assert normalize is True
            assert tokens == ["TOK:voyant rouge"]
            return FakeTensor([[0.6, 0.8]])

    class FakeTorch:
        class inference_mode:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(vision, "modele_clip", lambda: (FakeModele(), None))
    monkeypatch.setattr(
        vision, "tokenizer_clip", lambda: lambda textes: [f"TOK:{t}" for t in textes]
    )
    assert vision.encoder_textes(["voyant rouge"]) == [[0.6, 0.8]]
    assert vision.encoder_textes([]) == []
