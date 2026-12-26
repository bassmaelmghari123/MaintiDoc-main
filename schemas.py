"""Schémas Pydantic des sources, citations vérifiées et réponses structurées."""

from typing import Any, Literal

from pydantic import BaseModel, Field

StatutReponse = Literal[
    "answered",
    "needs_clarification",
    "insufficient_evidence",
    "access_denied",
]


class SourceRecuperee(BaseModel):
    """Représentation normalisée d'un élément documentaire ou visuel récupéré."""

    document_id: str
    document_name: str
    document_version: str = ""
    page_number: int = Field(ge=1)
    element_id: str
    element_type: str = "texte"
    equipment_type: str = "non_specifie"
    section: str = ""
    content: str = ""
    image_path: str | None = None
    access_group: str = "public"
    elements_ids: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """Référence documentaire ou visuelle associée à une affirmation."""

    document_id: str
    document_name: str
    document_version: str = ""
    page_number: int = Field(ge=1)
    element_id: str
    element_type: str = "texte"
    section: str = ""
    equipment_type: str = ""
    excerpt: str = ""
    image_path: str | None = None
    claim: str = ""
    verified: bool = False


class ActionProposee(BaseModel):
    """Action suggérée par l'assistant (ne s'exécute jamais automatiquement)."""

    action_type: Literal["draft_ticket", "request_clarification"]
    summary: str
    equipment_id: str | None = None
    requires_human_approval: bool = True


class ReponseMaintiDoc(BaseModel):
    """Sortie structurée complète avec traçabilité et gestion de l'incertitude."""

    status: StatutReponse
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: ActionProposee | None = None
    rejected_citations: list[dict[str, str]] = Field(default_factory=list)


def source_depuis_metadata(
    metadata: dict[str, Any], content: str = ""
) -> SourceRecuperee:
    """Normaliser un dictionnaire de métadonnées (canonique ou legacy)."""
    document_name = str(
        metadata.get("document_name") or metadata.get("source") or "inconnu"
    )
    page_number = max(1, int(metadata.get("page_number") or metadata.get("page") or 1))
    element_type = str(metadata.get("element_type") or metadata.get("type") or "texte")
    document_id = str(metadata.get("document_id") or document_name)
    image_path = metadata.get("image") or metadata.get("image_path")
    element_id = str(
        metadata.get("element_id")
        or image_path
        or f"{document_id}:p{page_number}:{element_type}:1"
    )
    elements_ids = [
        str(eid) for eid in (metadata.get("elements_ids") or []) if str(eid).strip()
    ]
    if element_id and element_id not in elements_ids:
        elements_ids.insert(0, element_id)
    return SourceRecuperee(
        document_id=document_id,
        document_name=document_name,
        document_version=str(
            metadata.get("document_version") or metadata.get("version") or ""
        ),
        page_number=page_number,
        element_id=element_id,
        element_type=element_type,
        equipment_type=str(metadata.get("equipment_type") or "non_specifie"),
        section=str(metadata.get("section") or ""),
        content=content,
        image_path=str(image_path) if image_path else None,
        access_group=str(metadata.get("access_group") or "public"),
        elements_ids=elements_ids,
    )
