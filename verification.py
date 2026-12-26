"""Vérification technique et factuelle des citations produites par MaintiDoc."""

import json
import re
from collections.abc import Callable

from prompts_loader import charger_prompt
from recherche import mots
from schemas import Citation, ReponseMaintiDoc, SourceRecuperee

SupportFn = Callable[[str, SourceRecuperee], tuple[bool, str | None]]

RE_TOKENS_CRITIQUES = re.compile(r"\b[a-z]{0,4}\d+(?:[.,]\d+)?[a-z%°]{0,4}\b", re.I)
SEUIL_RECOUVREMENT_MIN = 0.35


def _tokens_critiques(texte: str) -> set[str]:
    """Extraire les codes techniques et valeurs chiffrées sensibles d'un texte."""
    return {
        t.lower().replace(",", ".")
        for t in RE_TOKENS_CRITIQUES.findall(texte or "")
        if len(t) >= 1
    }


def _normaliser_nom(nom: str) -> str:
    return (nom or "").strip().lower()


def verifier_validite_technique(
    citation: Citation,
    sources_recuperees: list[SourceRecuperee],
    *,
    access_groups: list[str] | None = None,
) -> tuple[bool, str | None, SourceRecuperee | None]:
    """Contrôler que document, page, élément et droits correspondent aux sources.

    Ce contrôle vérifie l'intégrité technique de la référence, indépendamment
    du fait que le contenu soutienne réellement l'affirmation associée.
    """
    candidates_doc = [
        s
        for s in sources_recuperees
        if _normaliser_nom(s.document_id) == _normaliser_nom(citation.document_id)
        or _normaliser_nom(s.document_name) == _normaliser_nom(citation.document_name)
    ]
    if not candidates_doc:
        return (
            False,
            f"Document inexistant ou non récupéré : {citation.document_name} ({citation.document_id}).",
            None,
        )

    candidates_page = [
        s for s in candidates_doc if s.page_number == citation.page_number
    ]
    if not candidates_page:
        return (
            False,
            f"Page {citation.page_number} absente des sources récupérées pour {citation.document_name}.",
            None,
        )

    source_trouvee: SourceRecuperee | None = None
    for s in candidates_page:
        ids_valides = {s.element_id, *s.elements_ids}
        if s.image_path:
            ids_valides.add(s.image_path)
        if citation.element_id in ids_valides or (
            citation.image_path and s.image_path == citation.image_path
        ):
            source_trouvee = s
            break

    if source_trouvee is None:
        return (
            False,
            (
                f"Élément '{citation.element_id}' introuvable sur "
                f"{citation.document_name}, page {citation.page_number}."
            ),
            None,
        )

    if access_groups is not None and source_trouvee.access_group not in access_groups:
        return (
            False,
            f"Accès refusé au groupe '{source_trouvee.access_group}' pour {source_trouvee.document_name}.",
            source_trouvee,
        )

    return True, None, source_trouvee


def verifier_soutien_deterministe(
    affirmation: str,
    source: SourceRecuperee,
    *,
    excerpt: str = "",
) -> tuple[bool, str | None]:
    """Vérifier de manière déterministe que la source soutient l'affirmation.

    Exige :
    1. Que les codes techniques et valeurs chiffrées critiques de l'affirmation
       apparaissent dans le contenu de la source.
    2. Que le recouvrement lexical racinisé (français) atteigne le seuil minimal.
    """
    texte_source = f"{source.content}\n{source.section}\n{excerpt}".strip()
    if not texte_source:
        return False, "Contenu source vide : impossible de confirmer l'affirmation."

    critiques_claim = _tokens_critiques(affirmation)
    critiques_source = _tokens_critiques(source.content + " " + source.section)
    manquants = sorted(critiques_claim - critiques_source)
    if manquants:
        return (
            False,
            f"Valeurs ou codes non confirmés par la source : {', '.join(manquants)}.",
        )

    termes_claim = set(mots(affirmation))
    termes_source = set(mots(texte_source))
    if not termes_claim:
        return True, None
    ratio = len(termes_claim & termes_source) / len(termes_claim)
    if ratio < SEUIL_RECOUVREMENT_MIN:
        return (
            False,
            (
                f"Soutien lexical insuffisant ({ratio:.0%} < "
                f"{SEUIL_RECOUVREMENT_MIN:.0%}) entre la citation et l'affirmation."
            ),
        )
    return True, None


def verifier_soutien_llm(
    affirmation: str,
    source: SourceRecuperee,
    modele_fn: Callable[[str, str], str],
    *,
    prompt_name: str = "evidence_check_v1",
) -> tuple[bool, str | None]:
    """Appeler un vérificateur LLM via ``prompts/evidence_check_v1.yaml``.

    En cas de réponse invalide, retombe proprement sur le contrôle déterministe.
    """
    prompt = charger_prompt(prompt_name)
    message_user = prompt["user_template"].format(
        claim=affirmation,
        document_name=source.document_name,
        page_number=source.page_number,
        element_id=source.element_id,
        excerpt=source.content[:2000],
    )
    try:
        brut = modele_fn(prompt["system"], message_user)
        bloc = re.search(r"\{.*\}", brut, flags=re.DOTALL)
        donnees = json.loads(bloc.group(0) if bloc else brut)
        if isinstance(donnees, dict) and isinstance(donnees.get("supported"), bool):
            motif = None if donnees["supported"] else str(donnees.get("reason") or "")
            return donnees["supported"], motif or None
    except Exception:
        pass
    return verifier_soutien_deterministe(affirmation, source)


def _format_rejet(citation: Citation, etape: str, motif: str) -> dict[str, str]:
    return {
        "document_name": citation.document_name,
        "page_number": str(citation.page_number),
        "element_id": citation.element_id,
        "etape": etape,
        "motif": motif,
    }


def verifier_reponse(
    reponse: ReponseMaintiDoc,
    sources_recuperees: list[SourceRecuperee],
    *,
    access_groups: list[str] | None = None,
    support_fn: SupportFn | None = None,
) -> ReponseMaintiDoc:
    """Valider toutes les citations (validité technique ET soutien factuel).

    Les citations invalides ou inventées sont retirées de ``citations`` et
    enregistrées dans ``rejected_citations``. Si aucune preuve vérifiée ne
    subsiste pour une réponse ``answered``, le statut est dégradé explicitement
    vers ``access_denied``, ``needs_clarification`` ou ``insufficient_evidence``.
    """
    valides: list[Citation] = []
    rejets: list[dict[str, str]] = list(reponse.rejected_citations)
    incertitudes: list[str] = list(reponse.uncertainties)
    refus_acces = False

    for citation in reponse.citations:
        ok_tech, motif_tech, source = verifier_validite_technique(
            citation, sources_recuperees, access_groups=access_groups
        )
        if not ok_tech or source is None:
            if motif_tech and "Accès refusé" in motif_tech:
                refus_acces = True
            rejets.append(
                _format_rejet(citation, "technique", motif_tech or "Invalide")
            )
            continue

        affirmation = (citation.claim or reponse.answer).strip()
        if support_fn is not None:
            ok_soutien, motif_soutien = support_fn(affirmation, source)
        else:
            ok_soutien, motif_soutien = verifier_soutien_deterministe(
                affirmation, source, excerpt=citation.excerpt
            )
        if not ok_soutien:
            rejets.append(
                _format_rejet(
                    citation, "soutien", motif_soutien or "Affirmation non soutenue."
                )
            )
            continue

        valides.append(
            citation.model_copy(
                update={
                    "document_id": source.document_id,
                    "document_name": source.document_name,
                    "document_version": source.document_version
                    or citation.document_version,
                    "page_number": source.page_number,
                    "element_id": source.element_id
                    if citation.element_id not in source.elements_ids
                    else citation.element_id,
                    "element_type": source.element_type,
                    "section": source.section or citation.section,
                    "equipment_type": source.equipment_type or citation.equipment_type,
                    "image_path": source.image_path or citation.image_path,
                    "verified": True,
                }
            )
        )

    statut = reponse.status
    answer = reponse.answer
    if rejets and statut == "answered":
        note = (
            f"{len(rejets)} référence(s) non vérifiée(s) écartée(s) ; "
            "les affirmations associées doivent être confirmées dans les manuels."
        )
        if note not in incertitudes:
            incertitudes.append(note)

    if statut == "answered" and not valides:
        if refus_acces:
            statut = "access_denied"
            answer = (
                "Accès refusé : les sources nécessaires ne sont pas autorisées "
                "pour votre profil."
            )
        elif reponse.clarification_question:
            statut = "needs_clarification"
        else:
            statut = "insufficient_evidence"
            answer = (
                "L'information ne peut pas être confirmée à partir des preuves "
                "documentaires disponibles et vérifiées."
            )
            note_absence = "Aucune citation vérifiée ne soutient la réponse."
            if note_absence not in incertitudes:
                incertitudes.append(note_absence)

    return reponse.model_copy(
        update={
            "status": statut,
            "answer": answer,
            "citations": valides,
            "uncertainties": incertitudes,
            "rejected_citations": rejets,
        }
    )


def formater_citations_texte(reponse: ReponseMaintiDoc) -> str:
    """Rendre lisible en Markdown une réponse structurée et ses sources vérifiées."""
    sections = [reponse.answer.strip()]
    if reponse.observations:
        sections.append(
            "**Observations visuelles (à confirmer)** :\n"
            + "\n".join(f"- {obs}" for obs in reponse.observations)
        )
    if reponse.uncertainties:
        sections.append(
            "**Incertitudes / points de vigilance** :\n"
            + "\n".join(f"- {inc}" for inc in reponse.uncertainties)
        )
    if reponse.clarification_question:
        sections.append(
            f"**Clarification demandée** : {reponse.clarification_question}"
        )
    if reponse.citations:
        lignes_sources = []
        for c in reponse.citations:
            ref = f"- {c.document_name}, page {c.page_number}"
            if c.section:
                ref += f", section : {c.section}"
            if c.element_type == "figure" and c.image_path:
                ref += f", figure : {c.image_path}"
            elif c.element_id:
                ref += f", élément : {c.element_id}"
            lignes_sources.append(ref)
        sections.append("Sources consultées :\n" + "\n".join(lignes_sources))
    return "\n\n".join(s for s in sections if s)
