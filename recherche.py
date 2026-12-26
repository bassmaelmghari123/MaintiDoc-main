"""Recherche hybride (BM25 + BGE-M3 + CLIP texte-image) avec RRF et reranking."""

import logging
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from functools import lru_cache

import snowballstemmer
from langchain_core.documents import Document

from config import embeddings
from vision import encoder_textes

logger = logging.getLogger(__name__)

MOTS_VIDES = set(
    "a au aux avec ce ces comment dans de des du elle en est et fait il ils je la le "
    "les leur lui ma mais me mes mon ne nous on ou par pas pour que quel quelle "
    "quelles quels qui sa se ses son sur ta te tes ton tu un une vos votre vous "
    "explique expliquer etape etapes cite citer page pages manuel manuels utilise utilisees "
    "imprimante imprimantes appareil appareils produit produits".split()
)

RerankerFn = Callable[[str, list[Document]], list[Document]]


@lru_cache(maxsize=4096)
def mots(texte):
    texte = "".join(
        lettre
        for lettre in unicodedata.normalize("NFD", texte.lower())
        if not unicodedata.combining(lettre)
    )
    texte = re.sub(r"(?<=\w)-(?=\w)", "", texte)
    texte = re.sub(r"\b([a-z]+) (\d+)\b", r"\1\2", texte)
    termes = [
        mot
        for mot in re.findall(r"[a-z0-9]+", texte)
        if mot not in MOTS_VIDES and (len(mot) > 2 or any(c.isdigit() for c in mot))
    ]
    return snowballstemmer.stemmer("french").stemWords(termes)


def _cle_document(doc: Document) -> tuple:
    meta = doc.metadata
    return (meta.get("source"), meta.get("page"))


def fusionner_rrf(
    listes_classees: list[list[Document]],
    *,
    k: int = 60,
    poids: list[float] | None = None,
) -> list[Document]:
    """Fusionner plusieurs classements avec Reciprocal Rank Fusion (RRF).

    Chaque document reçoit la somme pondérée de ``poids[i] / (k + rang)`` (rang 1-indexé).
    Conserve le premier objet ``Document`` rencontré et stocke ``rrf_score`` dans ses métadonnées.
    """
    if poids is not None and len(poids) != len(listes_classees):
        raise ValueError("Le nombre de poids doit correspondre au nombre de listes.")
    facteurs = poids if poids is not None else [1.0] * len(listes_classees)
    scores: dict[tuple, float] = {}
    representants: dict[tuple, Document] = {}
    for liste, facteur in zip(listes_classees, facteurs):
        vues_liste: set[tuple] = set()
        for rang, doc in enumerate(liste, start=1):
            cle = _cle_document(doc)
            if cle in vues_liste:
                continue
            vues_liste.add(cle)
            scores[cle] = scores.get(cle, 0.0) + facteur / (k + rang)
            if cle not in representants:
                representants[cle] = doc
    cles_triees = sorted(scores.keys(), key=lambda c: -scores[c])
    return [
        Document(
            page_content=representants[cle].page_content,
            metadata={
                **representants[cle].metadata,
                "rrf_score": round(scores[cle], 6),
            },
        )
        for cle in cles_triees
    ]


def reranker_passages(
    question: str,
    candidats: list[Document],
    *,
    reranker_fn: RerankerFn | None = None,
) -> list[Document]:
    """Reclasser les passages candidats (hook prêt pour un reranker fine-tuné).

    Si ``reranker_fn`` est fourni, il est appelé directement. Sinon, applique un
    rescoring hybride léger combinant ``rrf_score`` et recouvrement lexical des
    termes techniques/codes de la question.
    """
    if not candidats:
        return []
    if reranker_fn is not None:
        return reranker_fn(question, list(candidats))
    termes_q = set(mots(question))
    codes_q = {t for t in termes_q if any(c.isdigit() for c in t)}

    def score_candidat(idx_doc: tuple[int, Document]) -> tuple[float, int]:
        idx, doc = idx_doc
        base_rrf = float(doc.metadata.get("rrf_score", 0.0))
        if not termes_q:
            return (base_rrf, -idx)
        termes_doc = set(mots(doc.page_content))
        entete = set(
            mots(
                "\n".join(doc.page_content.splitlines()[:4])
                + " "
                + str(doc.metadata.get("section", ""))
            )
        )
        ratio_couverture = len(termes_q & termes_doc) / len(termes_q)
        bonus_code = 0.02 * len(codes_q & termes_doc)
        bonus_entete = 0.005 * len(termes_q & entete)
        return (base_rrf + 0.015 * ratio_couverture + bonus_code + bonus_entete, -idx)

    return [
        doc for _, doc in sorted(enumerate(candidats), key=score_candidat, reverse=True)
    ]


def _kwargs_filtres(
    *,
    access_groups: list[str] | None = None,
    equipment_type: str | None = None,
) -> dict:
    filtres = {}
    if access_groups:
        filtres["access_groups"] = access_groups
    if equipment_type:
        filtres["equipment_type"] = equipment_type
    return filtres


def _construire_meta_page(
    source: str,
    numero: int,
    docs_page: list[Document],
    score_meta: dict | None = None,
) -> dict:
    """Préserver les métadonnées riches tout en conservant les clés legacy."""
    premier = docs_page[0].metadata if docs_page else {}
    elements_ids = list(
        dict.fromkeys(
            str(d.metadata["element_id"])
            for d in docs_page
            if d.metadata.get("element_id")
        )
    )
    types_presents = sorted(
        {
            str(d.metadata.get("element_type") or d.metadata.get("type") or "texte")
            for d in docs_page
        }
    )
    meta = {
        **premier,
        "source": source,
        "page": numero,
        "page_number": numero,
        "type": premier.get("type", "texte"),
        "types_presents": types_presents,
    }
    if elements_ids:
        meta["elements_ids"] = elements_ids
    if score_meta and "rrf_score" in score_meta:
        meta["rrf_score"] = score_meta["rrf_score"]
    return meta


def rechercher_passages(
    base,
    question,
    reformulation="",
    *,
    access_groups: list[str] | None = None,
    equipment_type: str | None = None,
    reranker_fn: RerankerFn | None = None,
    rrf_k: int = 60,
):
    extra_filtres = _kwargs_filtres(
        access_groups=access_groups, equipment_type=equipment_type
    )
    contenu = base.documents(**extra_filtres) if extra_filtres else base.documents()
    pages_indexees: dict[tuple, Document] = {}
    elements_par_page: dict[tuple, list[Document]] = {}
    for document in contenu:
        texte, metadata = document.page_content, document.metadata
        cle = (metadata["source"], metadata["page"])
        elements_par_page.setdefault(cle, []).append(document)
        if cle not in pages_indexees:
            pages_indexees[cle] = Document(page_content=texte, metadata=dict(metadata))
        else:
            pages_indexees[cle].page_content += "\n" + texte
    # Un fragment de table des matières ne doit pas passer devant la procédure.
    documents = [
        doc
        for doc in pages_indexees.values()
        if not (
            re.search(r"\.{5,}", doc.page_content)
            and doc.page_content.count(".") / max(len(doc.page_content), 1) >= 0.08
        )
    ]
    if not documents:
        return []
    cles_valides = {_cle_document(doc) for doc in documents}
    requete = set(mots(question + " " + reformulation))
    # Quand le modèle est nommé dans le fichier, rester dans son manuel.
    modeles = {
        mot for mot in mots(question) if re.fullmatch(r"[a-z]+\d+[a-z0-9]*", mot)
    }
    sources = {
        doc.metadata["source"]
        for doc in documents
        if modeles.intersection(mots(doc.metadata["source"]))
    }
    if sources:
        documents = [doc for doc in documents if doc.metadata["source"] in sources]
        cles_valides = {_cle_document(doc) for doc in documents}
        # Le modèle sert à choisir le manuel, pas à privilégier sa page de couverture.
        requete.difference_update(mots(" ".join(sources)))

    semantiques_bruts = base.proches(
        embeddings().get_query_embedding(question),
        sources=sources,
        **extra_filtres,
    )
    semantiques = [
        doc for doc in semantiques_bruts if _cle_document(doc) in cles_valides
    ]

    # BM25 : les mots rares, comme un code d'erreur, pèsent plus que « papier ».
    termes = [Counter(mots(doc.page_content)) for doc in documents]
    frequences = Counter(mot for termes_doc in termes for mot in termes_doc)
    moyenne = sum(sum(termes_doc.values()) for termes_doc in termes) / len(termes) or 1
    scores = []
    for doc, termes_doc in zip(documents, termes):
        longueur = sum(termes_doc.values())
        titre = set(mots("\n".join(doc.page_content.splitlines()[:5])))
        score = sum(
            math.log(
                1 + (len(documents) - frequences[mot] + 0.5) / (frequences[mot] + 0.5)
            )
            * (
                (termes_doc[mot] * 2.5)
                / (termes_doc[mot] + 1.5 * (0.25 + 0.75 * longueur / moyenne))
                + (mot in titre)
            )
            for mot in requete
            if termes_doc[mot]
        )
        scores.append(score)
    lexicaux = [
        documents[i]
        for i in sorted(range(len(documents)), key=lambda i: -scores[i])[:6]
        if scores[i] > 0
    ]

    # Fusion hybride BM25 + dense BGE-M3 par Reciprocal Rank Fusion puis reranking.
    fusionnes = fusionner_rrf([lexicaux, semantiques], k=rrf_k)
    ancres = reranker_passages(question, fusionnes, reranker_fn=reranker_fn)
    if not ancres:
        ancres = documents[:1]

    # Conserver les étapes qui continuent sur les deux pages suivantes.
    resultat, pages = [], set()
    for ancre in ancres:
        source, page = ancre.metadata["source"], ancre.metadata["page"]
        # Une page commençant à l'étape 4 ne doit pas perdre les étapes précédentes.
        texte_page = pages_indexees[(source, page)].page_content
        lignes = [ligne.strip() for ligne in texte_page.splitlines() if ligne.strip()]
        if lignes and lignes[0] == str(page):
            lignes = lignes[1:]
        debut = page - 1 if lignes and re.match(r"^[2-9]\d*[.)]", lignes[0]) else page
        for numero in range(max(1, debut), debut + 3):
            if (source, numero) in pages or (source, numero) not in cles_valides:
                continue
            docs_page = elements_par_page.get((source, numero), [])
            if docs_page:
                pages.add((source, numero))
                meta_page = _construire_meta_page(
                    source,
                    numero,
                    docs_page,
                    score_meta=ancre.metadata if numero == page else None,
                )
                texte_final = "\n".join(doc.page_content for doc in docs_page)[:3000]
                resultat.append(Document(page_content=texte_final, metadata=meta_page))
            if len(resultat) == 6:
                return resultat
    return resultat


def rechercher_figures_texte(
    figures,
    question: str,
    *,
    nombre: int = 2,
    sources: set[str] | None = None,
    access_groups: list[str] | None = None,
    equipment_type: str | None = None,
) -> list[Document]:
    """Rechercher des figures/schémas par similarité cosinus texte -> image CLIP.

    Se dégrade proprement en liste vide si l'encodeur CLIP texte n'est pas disponible.
    """
    if not question.strip():
        return []
    try:
        vecteur = encoder_textes([question])[0]
    except Exception as erreur:
        logger.warning("Encodage texte CLIP indisponible : %s", erreur)
        return []
    extra_filtres = _kwargs_filtres(
        access_groups=access_groups, equipment_type=equipment_type
    )
    return figures.proches(vecteur, nombre=nombre, sources=sources, **extra_filtres)


def figures_des_pages(figures, documents):
    resultat = []
    for doc in documents:
        contenu = figures.documents(
            criteres={"source": doc.metadata["source"], "page": doc.metadata["page"]}
        )
        # Écarter les petites icônes et préférer la figure principale de la page.
        contenu = [
            figure
            for figure in contenu
            if "bbox" not in figure.metadata
            or min(
                figure.metadata["bbox"][2] - figure.metadata["bbox"][0],
                figure.metadata["bbox"][3] - figure.metadata["bbox"][1],
            )
            >= 40
        ]
        if contenu:
            resultat.append(
                max(
                    contenu,
                    key=lambda figure: (
                        (
                            (figure.metadata["bbox"][2] - figure.metadata["bbox"][0])
                            * (figure.metadata["bbox"][3] - figure.metadata["bbox"][1])
                        )
                        if "bbox" in figure.metadata
                        else 0
                    ),
                )
            )
        if len(resultat) == 2:
            break
    return resultat
