"""Orchestration LangGraph complète pour MaintiDoc (RAG vérifié, MCP et validation humaine)."""

import re
from collections.abc import Callable
from typing import Any, Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from maintenance_service import (
    assainir_resultat_mcp,
    calculer_hash_ticket,
    generer_token_approbation,
    neutraliser_texte_non_fiable,
    verifier_permission,
)
from schemas import (
    ActionProposee,
    Citation,
    ReponseMaintiDoc,
    SourceRecuperee,
    source_depuis_metadata,
)
from verification import verifier_reponse

MAX_MCP_CALLS = 3
MAX_LLM_CALLS = 6

RE_EQUIPMENT_TEXTE = re.compile(r"\b([A-Za-z]{2,6}\d{2,5}-\d{3,6})\b")
RE_BESOIN_HISTORIQUE = re.compile(
    r"\b(historique|derni[èe]res?\s+interventions?|interventions?\s+pr[ée]c[ée]dentes?|d[ée]j[àa]\s+intervenu)\b",
    re.IGNORECASE,
)
RE_BESOIN_TICKETS = re.compile(
    r"\b(tickets?\s+ouverts?|tickets?\s+existants?|tickets?\s+en\s+cours|demandes?\s+en\s+cours)\b",
    re.IGNORECASE,
)
RE_DEMANDE_TICKET = re.compile(
    r"\b(pr[ée]pare[rz]?|cr[ée]e[rz]?|ouvrir|ouvre|brouillon)\b.{0,30}\bticket\b|\bticket\b.{0,20}\b(maintenance|si\s+n[ée]cessaire)\b",
    re.IGNORECASE,
)


class EtatMaintenance(TypedDict, total=False):
    question: str
    photo_reference: str
    user_id: str
    user_role: str
    access_groups: list[str]
    access_granted: bool
    equipment_id: str
    needs_history: bool
    needs_open_tickets: bool
    wants_ticket: bool
    visual_analysis: dict[str, Any]
    retrieved_docs: list[dict[str, Any]]
    sources_recuperees: list[dict[str, Any]]
    evidence_response: dict[str, Any]
    mcp_history: list[dict[str, Any]]
    mcp_open_tickets: list[dict[str, Any]]
    mcp_errors: list[str]
    injection_warnings: list[str]
    mcp_calls: int
    llm_calls: int
    max_mcp_calls: int
    max_llm_calls: int
    status: Literal[
        "answered",
        "needs_clarification",
        "insufficient_evidence",
        "access_denied",
        "awaiting_approval",
        "ticket_created",
        "ticket_cancelled",
        "budget_exceeded",
    ]
    answer: str
    ticket_draft: dict[str, Any] | None
    approval_decision: dict[str, Any] | None
    approval_token: str
    ticket_result: dict[str, Any] | None
    needs_reapproval: bool


def _extraire_equipment_id(question: str) -> str:
    match = RE_EQUIPMENT_TEXTE.search(question or "")
    return match.group(1).upper() if match else ""


def _analyser_demande_locale(question: str, equipment_id: str = "") -> dict[str, Any]:
    eq = (equipment_id or "").strip().upper() or _extraire_equipment_id(question)
    wants_ticket = bool(RE_DEMOINDE_OU_NON(question))
    needs_history = bool(RE_BESOIN_HISTORIQUE.search(question or ""))
    needs_open_tickets = bool(RE_BESOIN_TICKETS.search(question or "")) or wants_ticket
    return {
        "equipment_id": eq,
        "needs_history": needs_history,
        "needs_open_tickets": needs_open_tickets,
        "wants_ticket": wants_ticket,
    }


def RE_DEMOINDE_OU_NON(question: str) -> bool:
    return bool(RE_DEMANDE_TICKET.search(question or ""))


def construire_graphe_maintenance(
    *,
    analyze_image_fn: Callable[[str, str], dict[str, Any]] | None = None,
    retrieve_fn: Callable[[str, list[str], str], list[dict[str, Any]]] | None = None,
    generate_fn: Callable[[EtatMaintenance], dict[str, Any]] | None = None,
    get_history_fn: Callable[[str], Any] | None = None,
    get_open_tickets_fn: Callable[[str], Any] | None = None,
    create_ticket_fn: Callable[[str, str, str, str], dict[str, Any]] | None = None,
    checkpointer: Any | None = None,
):
    """Compiler le workflow LangGraph complet avec budgets et validation humaine.

    Les callbacks de dépendances sont injectables pour faciliter les tests
    reproductibles sans Ollama ni serveur réseau externe.
    """

    def check_access(etat: EtatMaintenance) -> dict[str, Any]:
        role = (etat.get("user_role") or "technician").strip().lower()
        groupes = list(etat.get("access_groups") or ["public"])
        autorise = verifier_permission(role, "read_docs") and bool(groupes)
        if not autorise:
            return {
                "access_granted": False,
                "status": "access_denied",
                "answer": "Accès refusé : permissions insuffisantes pour consulter ces documents.",
            }
        return {
            "access_granted": True,
            "user_role": role,
            "access_groups": groupes,
            "mcp_calls": int(etat.get("mcp_calls", 0)),
            "llm_calls": int(etat.get("llm_calls", 0)),
            "max_mcp_calls": int(etat.get("max_mcp_calls", MAX_MCP_CALLS)),
            "max_llm_calls": int(etat.get("max_llm_calls", MAX_LLM_CALLS)),
            "injection_warnings": list(etat.get("injection_warnings") or []),
            "mcp_errors": list(etat.get("mcp_errors") or []),
        }

    def analyze_request(etat: EtatMaintenance) -> dict[str, Any]:
        llm_calls = int(etat.get("llm_calls", 0))
        max_llm = int(etat.get("max_llm_calls", MAX_LLM_CALLS))
        if llm_calls >= max_llm:
            return {
                "status": "budget_exceeded",
                "answer": "Limite d'appels au modèle atteinte : traitement interrompu par sécurité.",
            }
        analyse = _analyser_demande_locale(
            etat.get("question", ""), etat.get("equipment_id", "")
        )
        return {
            **analyse,
            "llm_calls": llm_calls + 1,
        }

    def analyze_image(etat: EtatMaintenance) -> dict[str, Any]:
        photo_ref = etat.get("photo_reference", "")
        if not photo_ref:
            return {}
        llm_calls = int(etat.get("llm_calls", 0))
        max_llm = int(etat.get("max_llm_calls", MAX_LLM_CALLS))
        if llm_calls >= max_llm:
            return {
                "status": "budget_exceeded",
                "answer": "Limite d'appels au modèle atteinte avant l'analyse d'image.",
            }
        if analyze_image_fn is not None:
            analyse = analyze_image_fn(photo_ref, etat.get("question", ""))
        else:
            analyse = {
                "statut": "ok",
                "description": f"Photographie référencée ({photo_ref}), analyse VLM simulée.",
                "equipement_visible": etat.get("equipment_id") or "non_identifie",
                "a_confirmer": [],
            }
        avertissements = list(etat.get("injection_warnings") or [])
        if analyse.get("description"):
            propre, suspect = neutraliser_texte_non_fiable(analyse["description"])
            if suspect:
                avertissements.append("Injection détectée et ignorée dans la photo.")
            analyse = {**analyse, "description": propre}
        return {
            "visual_analysis": analyse,
            "llm_calls": llm_calls + 1,
            "injection_warnings": avertissements,
        }

    def retrieve_documents(etat: EtatMaintenance) -> dict[str, Any]:
        groupes = list(etat.get("access_groups") or ["public"])
        equipment_id = etat.get("equipment_id", "")
        bruts = (
            retrieve_fn(etat.get("question", ""), groupes, equipment_id)
            if retrieve_fn is not None
            else []
        )
        propres: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        avertissements = list(etat.get("injection_warnings") or [])
        for doc in bruts:
            meta = dict(doc.get("metadata") or {})
            texte_propre, suspect = neutraliser_texte_non_fiable(
                str(doc.get("content") or ""), max_len=2000
            )
            if suspect:
                avertissements.append(
                    f"Injection neutralisée dans le document {meta.get('source', 'inconnu')}."
                )
            src = source_depuis_metadata(meta, texte_propre)
            if src.access_group not in groupes:
                continue
            propres.append({"content": texte_propre, "metadata": meta})
            sources.append(src.model_dump())
        return {
            "retrieved_docs": propres,
            "sources_recuperees": sources,
            "injection_warnings": avertissements,
        }

    def verify_evidence(etat: EtatMaintenance) -> dict[str, Any]:
        sources = [
            SourceRecuperee.model_validate(s)
            for s in (etat.get("sources_recuperees") or [])
        ]
        if not sources:
            rep = ReponseMaintiDoc(
                status="insufficient_evidence",
                answer="Aucune preuve documentaire autorisée n'a été trouvée.",
                uncertainties=["Sources absentes ou inaccessibles."],
            )
            return {"evidence_response": rep.model_dump()}
        citations = [
            Citation(
                document_id=s.document_id,
                document_name=s.document_name,
                document_version=s.document_version,
                page_number=s.page_number,
                element_id=s.element_id,
                element_type=s.element_type,
                section=s.section,
                equipment_type=s.equipment_type,
                excerpt=s.content[:250],
                image_path=s.image_path,
                claim=s.content[:250],
            )
            for s in sources
        ]
        rep = verifier_reponse(
            ReponseMaintiDoc(
                status="answered",
                answer=sources[0].content[:300],
                citations=citations,
            ),
            sources,
            access_groups=etat.get("access_groups"),
        )
        return {"evidence_response": rep.model_dump()}

    def consult_mcp(etat: EtatMaintenance) -> dict[str, Any]:
        if not (etat.get("needs_history") or etat.get("needs_open_tickets")):
            return {}
        role = etat.get("user_role", "technician")
        if not verifier_permission(role, "read_maintenance"):
            return {
                "mcp_errors": [
                    *list(etat.get("mcp_errors") or []),
                    "Accès non autorisé aux outils MCP de maintenance.",
                ]
            }
        equipment_id = etat.get("equipment_id", "")
        if not equipment_id:
            return {
                "mcp_errors": [
                    *list(etat.get("mcp_errors") or []),
                    "Identifiant d'équipement requis pour consulter MCP.",
                ]
            }

        mcp_calls = int(etat.get("mcp_calls", 0))
        max_mcp = int(etat.get("max_mcp_calls", MAX_MCP_CALLS))
        history: list[dict[str, Any]] = list(etat.get("mcp_history") or [])
        open_tickets: list[dict[str, Any]] = list(etat.get("mcp_open_tickets") or [])
        erreurs: list[str] = list(etat.get("mcp_errors") or [])
        avertissements: list[str] = list(etat.get("injection_warnings") or [])

        if etat.get("needs_history") and get_history_fn is not None:
            if mcp_calls >= max_mcp:
                return {
                    "status": "budget_exceeded",
                    "answer": "Limite d'appels MCP atteinte.",
                    "mcp_calls": mcp_calls,
                }
            mcp_calls += 1
            try:
                brut_h = get_history_fn(equipment_id)
            except Exception as exc:
                erreurs.append(f"Erreur MCP historique : {exc}")
            else:
                propre_h = assainir_resultat_mcp(brut_h)
                if propre_h["injection_detected"]:
                    avertissements.append(
                        "Injection neutralisée dans l'historique MCP."
                    )
                if propre_h["status"] == "ok":
                    history = propre_h["items"]
                else:
                    erreurs.append(propre_h["error"])

        if etat.get("needs_open_tickets") and get_open_tickets_fn is not None:
            if mcp_calls >= max_mcp:
                return {
                    "status": "budget_exceeded",
                    "answer": "Limite d'appels MCP atteinte.",
                    "mcp_calls": mcp_calls,
                }
            mcp_calls += 1
            try:
                brut_t = get_open_tickets_fn(equipment_id)
            except Exception as exc:
                erreurs.append(f"Erreur MCP tickets ouverts : {exc}")
            else:
                propre_t = assainir_resultat_mcp(brut_t)
                if propre_t["injection_detected"]:
                    avertissements.append("Injection neutralisée dans les tickets MCP.")
                if propre_t["status"] == "ok":
                    open_tickets = propre_t["items"]
                else:
                    erreurs.append(propre_t["error"])

        return {
            "mcp_calls": mcp_calls,
            "mcp_history": history,
            "mcp_open_tickets": open_tickets,
            "mcp_errors": erreurs,
            "injection_warnings": avertissements,
        }

    def generate_answer(etat: EtatMaintenance) -> dict[str, Any]:
        llm_calls = int(etat.get("llm_calls", 0))
        max_llm = int(etat.get("max_llm_calls", MAX_LLM_CALLS))
        if llm_calls >= max_llm:
            return {
                "status": "budget_exceeded",
                "answer": "Limite d'appels au modèle atteinte avant la génération.",
            }
        if generate_fn is not None:
            gen = generate_fn(etat)
            return {
                "answer": str(gen.get("answer") or ""),
                "status": gen.get("status") or "answered",
                "llm_calls": llm_calls + 1,
            }

        rep_dict = etat.get("evidence_response") or {}
        lignes: list[str] = []
        if rep_dict.get("answer"):
            lignes.append(str(rep_dict["answer"]))
        visuel = etat.get("visual_analysis") or {}
        if visuel.get("statut") == "ok" and visuel.get("description"):
            lignes.append(
                f"Observation visuelle (à confirmer) : {visuel['description']}"
            )
        if etat.get("mcp_history"):
            lignes.append(
                f"Historique MCP ({len(etat['mcp_history'])} intervention(s)) consulté."
            )
        if etat.get("mcp_open_tickets"):
            lignes.append(
                f"Tickets ouverts MCP ({len(etat['mcp_open_tickets'])}) consultés."
            )
        if etat.get("injection_warnings"):
            lignes.append(
                "Sécurité : un contenu non fiable suspect a été neutralisé et ignoré."
            )
        return {
            "answer": "\n".join(lignes)
            or "Information insuffisante pour répondre avec certitude.",
            "status": rep_dict.get("status") or "insufficient_evidence",
            "llm_calls": llm_calls + 1,
        }

    def check_uncertainty(etat: EtatMaintenance) -> dict[str, Any]:
        if etat.get("status") == "budget_exceeded":
            return {}
        visuel = etat.get("visual_analysis") or {}
        if visuel.get("statut") == "illisible":
            return {
                "status": "needs_clarification",
                "answer": (
                    "La photographie est illisible : merci de fournir une photo plus nette "
                    "cadrant la zone ou la plaque signalétique."
                ),
            }
        if etat.get("wants_ticket") and not etat.get("equipment_id"):
            return {
                "status": "needs_clarification",
                "answer": (
                    "Pouvez-vous préciser l'identifiant de l'équipement (ex. PX200-0042) "
                    "avant de préparer le brouillon de ticket ?"
                ),
            }
        return {}

    def draft_ticket(etat: EtatMaintenance) -> dict[str, Any]:
        role = etat.get("user_role", "technician")
        if not verifier_permission(role, "draft_ticket"):
            return {
                "status": "access_denied",
                "answer": "Permissions insuffisantes pour préparer un ticket.",
                "ticket_draft": None,
            }
        equipment_id = etat.get("equipment_id", "").upper()
        titre = f"Intervention demandée sur {equipment_id}"[:120]
        description = (
            f"Demande : {etat.get('question', '').strip()}\n"
            f"Constat documentaire : {(etat.get('answer') or '').strip()}"
        )[:2000]
        idempotency_key = f"idem-{uuid4().hex[:12]}"
        content_hash = calculer_hash_ticket(equipment_id, titre, description)
        brouillon = {
            "equipment_id": equipment_id,
            "title": titre,
            "description": description,
            "idempotency_key": idempotency_key,
            "content_hash": content_hash,
            "proposed_action": ActionProposee(
                action_type="draft_ticket",
                summary=titre,
                equipment_id=equipment_id,
                requires_human_approval=True,
            ).model_dump(),
        }
        return {
            "ticket_draft": brouillon,
            "status": "awaiting_approval",
            "needs_reapproval": False,
        }

    def human_approval(etat: EtatMaintenance) -> dict[str, Any]:
        brouillon = etat.get("ticket_draft")
        if not brouillon:
            return {"status": "ticket_cancelled", "approval_token": ""}

        # Pause réelle LangGraph : retourne le contenu exact à approuver par l'utilisateur.
        decision = interrupt(
            {
                "type": "ticket_approval_required",
                "ticket_draft": {
                    "equipment_id": brouillon["equipment_id"],
                    "title": brouillon["title"],
                    "description": brouillon["description"],
                },
                "content_hash": brouillon["content_hash"],
                "message": (
                    "Approuvez-vous explicitement la création de ce ticket avec ce contenu exact ?"
                ),
            }
        )
        if not isinstance(decision, dict) or not decision.get("approved"):
            return {
                "approval_decision": decision if isinstance(decision, dict) else {},
                "approval_token": "",
                "status": "ticket_cancelled",
                "answer": "Création du ticket annulée : aucune approbation explicite reçue.",
            }

        # Si l'utilisateur (ou un flux) a modifié le contenu après validation,
        # le hash diffère : nouvelle approbation obligatoire !
        eq_final = str(
            decision.get("equipment_id") or brouillon["equipment_id"]
        ).upper()
        titre_final = str(decision.get("title") or brouillon["title"])
        desc_final = str(decision.get("description") or brouillon["description"])
        hash_actuel = calculer_hash_ticket(eq_final, titre_final, desc_final)
        hash_valide = str(decision.get("approved_hash") or brouillon["content_hash"])
        if hash_actuel != hash_valide:
            nouveau_brouillon = {
                **brouillon,
                "equipment_id": eq_final,
                "title": titre_final,
                "description": desc_final,
                "content_hash": hash_actuel,
            }
            return {
                "ticket_draft": nouveau_brouillon,
                "approval_token": "",
                "needs_reapproval": True,
                "status": "awaiting_approval",
                "answer": (
                    "Le contenu du ticket a été modifié après validation : "
                    "une nouvelle approbation explicite est obligatoire."
                ),
            }

        role = etat.get("user_role", "technician")
        if not verifier_permission(role, "create_ticket"):
            return {
                "approval_token": "",
                "status": "access_denied",
                "answer": "Accès refusé : rôle non autorisé à créer un ticket.",
            }

        token = generer_token_approbation(
            user_id=str(etat.get("user_id") or "tech_demo"),
            role=role,
            equipment_id=eq_final,
            title=titre_final,
            description=desc_final,
            idempotency_key=brouillon["idempotency_key"],
        )
        return {
            "approval_decision": decision,
            "approval_token": token,
            "needs_reapproval": False,
        }

    def create_ticket(etat: EtatMaintenance) -> dict[str, Any]:
        brouillon = etat.get("ticket_draft")
        token = etat.get("approval_token", "")
        if not brouillon or not token:
            return {
                "status": "access_denied",
                "answer": "Création refusée : approbation explicite manquante.",
            }
        mcp_calls = int(etat.get("mcp_calls", 0))
        max_mcp = int(etat.get("max_mcp_calls", MAX_MCP_CALLS))
        if mcp_calls >= max_mcp:
            return {
                "status": "budget_exceeded",
                "answer": "Limite d'appels MCP atteinte avant la création du ticket.",
            }
        if create_ticket_fn is None:
            return {
                "status": "access_denied",
                "answer": "Outil MCP de création de ticket non configuré.",
            }

        resultat = create_ticket_fn(
            brouillon["equipment_id"],
            brouillon["title"],
            brouillon["description"],
            token,
        )
        if resultat.get("status") != "ok":
            return {
                "mcp_calls": mcp_calls + 1,
                "ticket_result": resultat,
                "status": "access_denied",
                "answer": f"Création refusée par le serveur MCP : {resultat.get('error', 'erreur')}",
            }
        ticket = resultat["ticket"]
        mention_doublon = (
            " (ticket existant réutilisé — idempotence)"
            if resultat.get("duplicate")
            else ""
        )
        return {
            "mcp_calls": mcp_calls + 1,
            "ticket_result": resultat,
            "status": "ticket_created",
            "answer": (
                f"Ticket créé : {ticket['ticket_id']} pour {ticket['equipment_id']}"
                f"{mention_doublon}."
            ),
        }

    def router_apres_acces(etat: EtatMaintenance) -> str:
        return "analyze_request" if etat.get("access_granted") else END

    def router_apres_analyse(etat: EtatMaintenance) -> str:
        if etat.get("status") == "budget_exceeded":
            return END
        if etat.get("photo_reference"):
            return "analyze_image"
        return "retrieve_documents"

    def router_apres_image(etat: EtatMaintenance) -> str:
        return END if etat.get("status") == "budget_exceeded" else "retrieve_documents"

    def router_apres_preuves(etat: EtatMaintenance) -> str:
        if etat.get("needs_history") or etat.get("needs_open_tickets"):
            return "consult_mcp"
        return "generate_answer"

    def router_apres_mcp(etat: EtatMaintenance) -> str:
        return END if etat.get("status") == "budget_exceeded" else "generate_answer"

    def router_apres_generation(etat: EtatMaintenance) -> str:
        return END if etat.get("status") == "budget_exceeded" else "check_uncertainty"

    def router_apres_incertitude(etat: EtatMaintenance) -> str:
        if etat.get("status") == "needs_clarification":
            return END
        if etat.get("wants_ticket") and etat.get("equipment_id"):
            return "draft_ticket"
        return END

    def router_apres_brouillon(etat: EtatMaintenance) -> str:
        return "human_approval" if etat.get("ticket_draft") else END

    def router_apres_approbation(etat: EtatMaintenance) -> str:
        if etat.get("needs_reapproval"):
            return "human_approval"
        if etat.get("approval_token"):
            return "create_ticket"
        return END

    graphe = StateGraph(EtatMaintenance)
    graphe.add_node("check_access", check_access)
    graphe.add_node("analyze_request", analyze_request)
    graphe.add_node("analyze_image", analyze_image)
    graphe.add_node("retrieve_documents", retrieve_documents)
    graphe.add_node("verify_evidence", verify_evidence)
    graphe.add_node("consult_mcp", consult_mcp)
    graphe.add_node("generate_answer", generate_answer)
    graphe.add_node("check_uncertainty", check_uncertainty)
    graphe.add_node("draft_ticket", draft_ticket)
    graphe.add_node("human_approval", human_approval)
    graphe.add_node("create_ticket", create_ticket)

    graphe.add_edge(START, "check_access")
    graphe.add_conditional_edges(
        "check_access",
        router_apres_acces,
        {"analyze_request": "analyze_request", END: END},
    )
    graphe.add_conditional_edges(
        "analyze_request",
        router_apres_analyse,
        {
            "analyze_image": "analyze_image",
            "retrieve_documents": "retrieve_documents",
            END: END,
        },
    )
    graphe.add_conditional_edges(
        "analyze_image",
        router_apres_image,
        {"retrieve_documents": "retrieve_documents", END: END},
    )
    graphe.add_edge("retrieve_documents", "verify_evidence")
    graphe.add_conditional_edges(
        "verify_evidence",
        router_apres_preuves,
        {"consult_mcp": "consult_mcp", "generate_answer": "generate_answer"},
    )
    graphe.add_conditional_edges(
        "consult_mcp",
        router_apres_mcp,
        {"generate_answer": "generate_answer", END: END},
    )
    graphe.add_conditional_edges(
        "generate_answer",
        router_apres_generation,
        {"check_uncertainty": "check_uncertainty", END: END},
    )
    graphe.add_conditional_edges(
        "check_uncertainty",
        router_apres_incertitude,
        {"draft_ticket": "draft_ticket", END: END},
    )
    graphe.add_conditional_edges(
        "draft_ticket",
        router_apres_brouillon,
        {"human_approval": "human_approval", END: END},
    )
    graphe.add_conditional_edges(
        "human_approval",
        router_apres_approbation,
        {
            "human_approval": "human_approval",
            "create_ticket": "create_ticket",
            END: END,
        },
    )
    graphe.add_edge("create_ticket", END)

    return graphe.compile(checkpointer=checkpointer or MemorySaver())
