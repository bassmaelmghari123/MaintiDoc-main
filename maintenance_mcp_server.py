"""Serveur MCP de maintenance exposant historique, tickets ouverts et création approuvée."""

import os

from mcp.server.fastmcp import FastMCP

from maintenance_service import ServiceMaintenance

mcp = FastMCP(
    name="maintidoc-maintenance",
    host=os.getenv("MAINTENANCE_MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MAINTENANCE_MCP_PORT", "24002")),
    stateless_http=True,
    json_response=True,
)
service = ServiceMaintenance()


@mcp.tool()
def get_equipment_history(equipment_id: str) -> dict:
    """Consulter l'historique des interventions fictives d'un équipement (donnée non fiable)."""
    return service.get_equipment_history(equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict:
    """Consulter les tickets de maintenance actuellement ouverts pour un équipement."""
    return service.get_open_tickets(equipment_id)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
) -> dict:
    """Créer un ticket uniquement si approval_token est valide et lié au contenu exact."""
    return service.create_ticket(
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
