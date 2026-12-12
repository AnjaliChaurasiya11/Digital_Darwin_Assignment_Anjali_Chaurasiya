from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from app.config import Settings
from services.database import CRM

server = MCPServer("crm_db")
Identifier = Annotated[str, Field(min_length=1, max_length=64)]


@server.tool()
def customer_get(customer_id: Identifier) -> dict[str, Any]:
    """Retrieve the customer record for an exact customer ID."""
    return {"customer": CRM(Settings.load().database).customer(customer_id)}


@server.tool()
def orders_list(customer_id: Identifier) -> dict[str, Any]:
    """List orders for an exact customer ID."""
    return {"orders": CRM(Settings.load().database).orders(customer_id)}


@server.tool()
def order_get(order_id: Identifier) -> dict[str, Any]:
    """Retrieve an exact order, its owner and purchased units with SKUs and prices."""
    return {"order": CRM(Settings.load().database).order(order_id)}


@server.tool()
def refunds_list(customer_id: Identifier) -> dict[str, Any]:
    """List recorded refunds across all orders of an exact customer ID."""
    return {"refunds": CRM(Settings.load().database).refunds(customer_id)}


if __name__ == "__main__":
    server.run(transport="stdio")
