import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from app.config import Settings
from app.llm_client import LLM
from app.mcp_client import MCP
from app.orchestrator import Orchestrator, unresolved
from app.schemas import Case
from app.tracing import Trace


async def cases(path: Path, orchestrator: Orchestrator) -> AsyncIterator[tuple]:
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            trace = Trace()
            identifier = "invalid-row-" + str(line_number)
            try:
                value = json.loads(line)
                case = Case.model_validate(value)
                if case.case_id.casefold() in seen:
                    raise ValueError("Duplicate case ID.")
                identifier = case.case_id
                seen.add(identifier.casefold())
            except (ValueError, TypeError):
                while identifier.casefold() in seen:
                    identifier += "-"
                seen.add(identifier.casefold())
                result = unresolved(identifier, "abstained", "other", "This input row could not be read as a unique valid case.")
                trace.add("orchestrator", "error", status="invalid_case")
                trace.add("orchestrator", "final", args={"llm_calls": 0}, status=result.status)
            else:
                result = await orchestrator.run(case, trace)
            yield result, trace


async def run(path: Path, output: Path):
    settings = Settings.load()
    output.mkdir(parents=True, exist_ok=True)
    traces = output / "traces"
    traces.mkdir(exist_ok=True)
    async with LLM(settings) as llm, MCP(settings) as mcp:
        orchestrator = Orchestrator(llm, mcp)
        with (output / "results.jsonl").open("w", encoding="utf-8") as results:
            async for result, trace in cases(path, orchestrator):
                results.write(result.model_dump_json() + "\n")
                trace.write(traces / (result.case_id + ".jsonl"))


def main():
    parser = argparse.ArgumentParser(description="Answer customer support cases with MCP-backed agents.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    path = args.input
    if path == Path("cases.jsonl") and not path.exists():
        path = Path("data") / path
    asyncio.run(run(path, args.output))


if __name__ == "__main__":
    main()
