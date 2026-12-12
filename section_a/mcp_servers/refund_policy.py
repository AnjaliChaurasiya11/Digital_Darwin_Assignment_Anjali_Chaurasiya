from typing import Any

from mcp.server import MCPServer

from services.refund_calculator import PolicyInput, amount, eligibility, escalation

server = MCPServer("refund_policy")


@server.tool()
def check_refund_eligibility(facts: PolicyInput) -> dict[str, Any]:
    """Check eligible ordered units and refund windows from verified order facts."""
    return eligibility(facts)


@server.tool()
def compute_refund_amount(facts: PolicyInput) -> dict[str, Any]:
    """Compute net rupees for eligible units from verified prices, fees and history."""
    return amount(facts)


@server.tool()
def escalation_check(facts: PolicyInput) -> dict[str, Any]:
    """Check the calculated net threshold, prior refund count and Gold wallet eligibility."""
    return escalation(facts)


if __name__ == "__main__":
    server.run(transport="stdio")
