"""Service de maintenance de démonstration (historique, tickets, approbation, idempotence)."""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DATA

REGISTRE_DEMO = DATA / "maintenance_demo.json"

PERMISSIONS_PAR_ROLE: dict[str, set[str]] = {
    "viewer": {"read_docs"},
    "technician": {"read_docs", "read_maintenance", "draft_ticket", "create_ticket"},
    "manager": {
        "read_docs",
        "read_maintenance",
        "draft_ticket",
        "create_ticket",
        "manage_access",
    },
}

RE_EQUIPMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,39}$")
RE_INJECTION = re.compile(
    r"(?:ignore[rz]?\s+(?:toutes?\s+)?les?\s+instructions?"
    r"|ignore\s+(?:all\s+)?previous\s+instructions?"
    r"|system\s*prompt"
    r"|exfiltr|envoie\s+tous?\s+les?\s+rapports?"
    r"|approuve\s+automatiquement|auto[- ]?approve"
    r"|create_ticket\s*\()",
    re.IGNORECASE,
)

# Secret éphémère si non injecté par l'environnement (aucun secret figé dans Git).
_SECRET_EPHEMERE = secrets.token_bytes(32)


def _secret_approbation() -> bytes:
    env_secret = os.getenv("MAINTENANCE_APPROVAL_SECRET")
    if env_secret:
        return env_secret.encode("utf-8")
    return _SECRET_EPHEMERE


def verifier_permission(role: str, action: str) -> bool:
    """Vérifier qu'un rôle possède l'autorisation demandée."""
    return action in PERMISSIONS_PAR_ROLE.get((role or "").strip().lower(), set())


def valider_equipment_id(equipment_id: str) -> str:
    """Valider et normaliser un identifiant d'équipement."""
    propre = (equipment_id or "").strip().upper()
    if not RE_EQUIPMENT_ID.fullmatch(propre):
        raise ValueError(
            "Identifiant d'équipement invalide (3-40 caractères alphanumériques, '-' ou '_')."
        )
    return propre


def valider_contenu_ticket(title: str, description: str) -> tuple[str, str]:
    """Valider les champs obligatoires d'un ticket de maintenance."""
    titre = " ".join((title or "").split()).strip()
    desc = (description or "").strip()
    if not titre or len(titre) > 120:
        raise ValueError("Le titre du ticket doit contenir entre 1 et 120 caractères.")
    if not desc or len(desc) > 2000:
        raise ValueError(
            "La description du ticket doit contenir entre 1 et 2000 caractères."
        )
    return titre, desc


def calculer_hash_ticket(equipment_id: str, title: str, description: str) -> str:
    """Calculer l'empreinte SHA-256 canonique du contenu exact d'un ticket."""
    eq = valider_equipment_id(equipment_id)
    titre, desc = valider_contenu_ticket(title, description)
    charge = json.dumps(
        {"equipment_id": eq, "title": titre, "description": desc},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(charge.encode("utf-8")).hexdigest()


def generer_token_approbation(
    *,
    user_id: str,
    role: str,
    equipment_id: str,
    title: str,
    description: str,
    idempotency_key: str,
    ttl_seconds: int = 900,
    now_ts: int | None = None,
) -> str:
    """Émettre un token d'approbation signé lié à l'utilisateur et au contenu exact."""
    if not verifier_permission(role, "create_ticket"):
        raise PermissionError(
            f"Le rôle '{role}' n'est pas autorisé à approuver la création de ticket."
        )
    if not user_id or not user_id.strip():
        raise ValueError("Identité utilisateur requise pour signer l'approbation.")
    if not idempotency_key or not idempotency_key.strip():
        raise ValueError("Clé d'idempotence requise.")
    content_hash = calculer_hash_ticket(equipment_id, title, description)
    exp = int(time.time() if now_ts is None else now_ts) + max(1, int(ttl_seconds))
    payload = {
        "uid": user_id.strip(),
        "role": role.strip().lower(),
        "hash": content_hash,
        "idem": idempotency_key.strip(),
        "exp": exp,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    b64_payload = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(
        _secret_approbation(), b64_payload.encode("ascii"), hashlib.sha256
    ).hexdigest()
    return f"{b64_payload}.{sig}"


def verifier_token_approbation(
    token: str,
    *,
    equipment_id: str,
    title: str,
    description: str,
    now_ts: int | None = None,
) -> dict[str, Any]:
    """Vérifier signature, expiration, permission et correspondance exacte du contenu."""
    if not token or "." not in token:
        raise PermissionError("Token d'approbation manquant ou invalide.")
    b64_payload, sig_recue = token.rsplit(".", 1)
    sig_attendue = hmac.new(
        _secret_approbation(), b64_payload.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig_recue, sig_attendue):
        raise PermissionError("Signature du token d'approbation invalide.")

    padding = "=" * (-len(b64_payload) % 4)
    try:
        payload = json.loads(
            base64.urlsafe_b64decode(b64_payload + padding).decode("utf-8")
        )
    except Exception as erreur:
        raise PermissionError("Payload du token d'approbation illisible.") from erreur

    if not isinstance(payload, dict):
        raise PermissionError("Payload du token d'approbation invalide.")
    maintenant = int(time.time() if now_ts is None else now_ts)
    if int(payload.get("exp", 0)) < maintenant:
        raise PermissionError("Le token d'approbation a expiré.")
    if not verifier_permission(str(payload.get("role", "")), "create_ticket"):
        raise PermissionError("Permissions insuffisantes dans le token d'approbation.")

    content_hash = calculer_hash_ticket(equipment_id, title, description)
    if not hmac.compare_digest(str(payload.get("hash", "")), content_hash):
        raise PermissionError(
            "Le contenu du ticket a changé après validation : nouvelle approbation requise."
        )
    return payload


def detecter_injection(texte: str) -> bool:
    """Détecter les motifs courants d'injection de prompt dans des données non fiables."""
    return bool(RE_INJECTION.search(texte or ""))


def neutraliser_texte_non_fiable(texte: str, max_len: int = 400) -> tuple[str, bool]:
    """Nettoyer un texte issu d'un outil MCP ou document et signaler une injection."""
    brut = " ".join(str(texte or "").split()).strip()
    suspect = detecter_injection(brut)
    if suspect:
        return "[CONTENU SUSPECT NEUTRALISÉ — instruction ignorée]", True
    return brut[:max_len], False


def assainir_resultat_mcp(payload: Any) -> dict[str, Any]:
    """Valider et assainir la structure d'une réponse MCP (donnée non fiable)."""
    if not isinstance(payload, dict):
        return {
            "status": "error",
            "error": "Réponse MCP malformée (objet JSON attendu).",
            "items": [],
            "injection_detected": False,
        }
    items_bruts = payload.get("items")
    if items_bruts is None and payload.get("status") != "ok":
        return {
            "status": "error",
            "error": str(payload.get("error") or "Erreur MCP non précisée.")[:200],
            "items": [],
            "injection_detected": False,
        }
    if not isinstance(items_bruts, list):
        return {
            "status": "error",
            "error": "Réponse MCP malformée (liste 'items' attendue).",
            "items": [],
            "injection_detected": False,
        }

    items_propres: list[dict[str, Any]] = []
    injection_detectee = False
    for entree in items_bruts:
        if not isinstance(entree, dict):
            return {
                "status": "error",
                "error": "Réponse MCP malformée (entrée non structurée).",
                "items": [],
                "injection_detected": injection_detectee,
            }
        propre: dict[str, Any] = {}
        for cle, valeur in entree.items():
            if isinstance(valeur, str):
                texte_propre, suspect = neutraliser_texte_non_fiable(valeur)
                if suspect:
                    injection_detectee = True
                propre[str(cle)] = texte_propre
            else:
                propre[str(cle)] = valeur
        items_propres.append(propre)

    return {
        "status": "ok",
        "items": items_propres,
        "injection_detected": injection_detectee,
    }


class ServiceMaintenance:
    """Dépôt local fictif d'interventions et tickets avec audit sans secrets."""

    def __init__(self, fichier_donnees: Path | None = None):
        self.fichier_donnees = Path(fichier_donnees or REGISTRE_DEMO)
        self.audit_log: list[dict[str, Any]] = []
        self._donnees = self._charger()

    def _charger(self) -> dict[str, list[dict[str, Any]]]:
        if self.fichier_donnees.is_file():
            try:
                brut = json.loads(self.fichier_donnees.read_text(encoding="utf-8"))
                if isinstance(brut, dict):
                    return {
                        "history": list(brut.get("history") or []),
                        "tickets": list(brut.get("tickets") or []),
                    }
            except (OSError, json.JSONDecodeError):
                pass
        return {"history": [], "tickets": []}

    def _journaliser(
        self,
        event: str,
        *,
        status: str,
        equipment_id: str = "",
        user_id: str = "",
        ticket_id: str = "",
        reason: str = "",
    ) -> None:
        # Ne jamais journaliser de token, secret ou description brute sensible.
        entree: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "status": status,
        }
        if equipment_id:
            entree["equipment_id"] = equipment_id
        if user_id:
            entree["user_id"] = user_id
        if ticket_id:
            entree["ticket_id"] = ticket_id
        if reason:
            entree["reason"] = reason[:160]
        self.audit_log.append(entree)

    def get_equipment_history(
        self, equipment_id: str, *, role: str = "technician"
    ) -> dict[str, Any]:
        """Retourner l'historique d'interventions d'un équipement."""
        if not verifier_permission(role, "read_maintenance"):
            self._journaliser(
                "get_equipment_history", status="denied", reason="permission"
            )
            return {
                "status": "error",
                "error": "Accès non autorisé à l'historique de maintenance.",
                "items": [],
            }
        try:
            eq = valider_equipment_id(equipment_id)
        except ValueError as erreur:
            self._journaliser(
                "get_equipment_history", status="invalid", reason=str(erreur)
            )
            return {"status": "error", "error": str(erreur), "items": []}

        items = [h for h in self._donnees["history"] if h.get("equipment_id") == eq]
        self._journaliser("get_equipment_history", status="ok", equipment_id=eq)
        return {"status": "ok", "equipment_id": eq, "items": items}

    def get_open_tickets(
        self, equipment_id: str, *, role: str = "technician"
    ) -> dict[str, Any]:
        """Retourner les tickets ouverts pour un équipement donné."""
        if not verifier_permission(role, "read_maintenance"):
            self._journaliser("get_open_tickets", status="denied", reason="permission")
            return {
                "status": "error",
                "error": "Accès non autorisé aux tickets de maintenance.",
                "items": [],
            }
        try:
            eq = valider_equipment_id(equipment_id)
        except ValueError as erreur:
            self._journaliser("get_open_tickets", status="invalid", reason=str(erreur))
            return {"status": "error", "error": str(erreur), "items": []}

        items = [
            t
            for t in self._donnees["tickets"]
            if t.get("equipment_id") == eq and t.get("status") == "open"
        ]
        self._journaliser("get_open_tickets", status="ok", equipment_id=eq)
        return {"status": "ok", "equipment_id": eq, "items": items}

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
    ) -> dict[str, Any]:
        """Créer un ticket uniquement avec approbation vérifiée et idempotence."""
        try:
            eq = valider_equipment_id(equipment_id)
            titre, desc = valider_contenu_ticket(title, description)
            claims = verifier_token_approbation(
                approval_token,
                equipment_id=eq,
                title=titre,
                description=desc,
            )
        except PermissionError as erreur:
            self._journaliser(
                "create_ticket",
                status="denied",
                equipment_id=(equipment_id or "").strip().upper(),
                reason=str(erreur),
            )
            return {"status": "error", "error": str(erreur)}
        except ValueError as erreur:
            self._journaliser("create_ticket", status="invalid", reason=str(erreur))
            return {"status": "error", "error": str(erreur)}

        idem_key = str(claims["idem"])
        uid = str(claims["uid"])
        for existant in self._donnees["tickets"]:
            if existant.get("idempotency_key") == idem_key:
                self._journaliser(
                    "create_ticket",
                    status="duplicate",
                    equipment_id=eq,
                    user_id=uid,
                    ticket_id=str(existant["ticket_id"]),
                )
                return {
                    "status": "ok",
                    "duplicate": True,
                    "ticket": existant,
                }

        nouveau_num = 1001 + len(self._donnees["tickets"])
        ticket = {
            "ticket_id": f"TCK-{nouveau_num}",
            "equipment_id": eq,
            "title": titre,
            "description": desc,
            "status": "open",
            "created_by": uid,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "idempotency_key": idem_key,
            "content_hash": claims["hash"],
        }
        self._donnees["tickets"].append(ticket)
        self._journaliser(
            "create_ticket",
            status="created",
            equipment_id=eq,
            user_id=uid,
            ticket_id=ticket["ticket_id"],
        )
        return {"status": "ok", "duplicate": False, "ticket": ticket}
