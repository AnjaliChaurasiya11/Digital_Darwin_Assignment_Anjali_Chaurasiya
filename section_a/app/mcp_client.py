import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass

from jsonschema import validate
from mcp import Client, StdioServerParameters

from app.config import ROOT, Settings

SERVER_NAMES = ("helpdesk_kb", "crm_db", "refund_policy")


@dataclass
class Tool:
    client: Client
    description: str
    schema: dict


class MCP:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.tools: dict[str, Tool] = {}

    async def __aenter__(self):
        self.stack = AsyncExitStack()
        try:
            for name in SERVER_NAMES:
                parameters = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "mcp_servers." + name],
                    cwd=ROOT,
                    env={"DATA_DB": str(self.settings.database), "DOCS_DIR": str(self.settings.documents)},
                )
                client = await self.stack.enter_async_context(Client(parameters))
                listing = await client.list_tools()
                if listing.next_cursor:
                    raise RuntimeError("Unexpected paginated tool list.")
                for tool in listing.tools:
                    self.tools[tool.name] = Tool(client, tool.description or "", tool.input_schema)
        except BaseException:
            await self.stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc):
        return await self.stack.__aexit__(*exc)

    async def call(self, name: str, arguments: dict) -> dict:
        tool = self.tools[name]
        validate(arguments, tool.schema)
        result = await tool.client.call_tool(name, arguments)
        if result.is_error or not isinstance(result.structured_content, dict):
            raise RuntimeError(f"MCP tool failed: {name}")
        return result.structured_content
