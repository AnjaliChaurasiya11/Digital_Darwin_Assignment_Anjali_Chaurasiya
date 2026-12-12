from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from app.config import Settings
from services.knowledge_search import KnowledgeBase

server = MCPServer("helpdesk_kb")


@server.tool()
def kb_search(query: Annotated[str, Field(min_length=1, max_length=1000)]) -> dict[str, Any]:
    """Find relevant Saathi Mart articles for an English or Hinglish query."""
    return {"articles": KnowledgeBase(Settings.load().documents).search(query)}


@server.tool()
def kb_get_article(article_id: Annotated[str, Field(pattern=r"^KB-[0-9]{3,}$")]) -> dict[str, Any]:
    """Read a known Saathi Mart article by its exact article identifier."""
    return {"article": KnowledgeBase(Settings.load().documents).article(article_id)}


if __name__ == "__main__":
    server.run(transport="stdio")
