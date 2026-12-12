import argparse
import asyncio
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from app.config import Settings
from app.llm_client import LLM
from app.mcp_client import MCP
from app.orchestrator import Orchestrator
from app.schemas import Case
from app.tracing import Trace

GRADED_FIELDS = ("category", "priority", "refund_eligible", "refund_amount_inr")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rate(passed, total):
    return round(passed / total, 6) if total else None


def score(expected, result, trace):
    tools = {step["tool"] for step in trace.events if step["event"] == "tool_call"}
    agents = {step["agent"] for step in trace.events if step["event"] == "delegate"}
    matched = result.status == expected["status"] and all(
        getattr(result.final_answer, field) == expected[field] for field in GRADED_FIELDS
    )
    required_citations = set(expected["required_citations"])
    actual = set(result.citations)
    return {
        "case_id": expected["case_id"],
        "answer_correct": matched,
        "agent_choice_correct": set(expected["required_agents"]) <= agents,
        "tool_choice_correct": set(expected["required_tools"]) <= tools,
        "citation_correct": required_citations <= actual if required_citations else not actual or result.status == "answered",
        "required_citations_found": len(required_citations & actual),
        "required_citations": len(required_citations),
    }


async def evaluate(data, expected_path, output):
    settings = Settings.load()
    if not settings.model:
        raise SystemExit("Set LLM_MODEL before running the live evaluation.")
    input_cases = [Case.model_validate(record) for record in rows(data)]
    expected_by_id = {record["case_id"]: record for record in rows(expected_path)}
    if len(input_cases) != 20 or {case.case_id for case in input_cases} != set(expected_by_id):
        raise ValueError("The evaluation needs 20 matching input and expected-answer IDs.")
    cases_output = output.parent / "case_results.jsonl"
    trace_root = output.parent / "traces"
    trace_root.mkdir(parents=True, exist_ok=True)
    scored = []
    abstentions = []
    with tempfile.TemporaryDirectory() as missing_dir:
        broken_settings = replace(settings, database=Path(missing_dir) / "missing.sqlite")
        async with LLM(settings) as llm, MCP(settings) as mcp, MCP(broken_settings) as broken_mcp:
            good = Orchestrator(llm, mcp)
            faulty = Orchestrator(llm, broken_mcp)
            with cases_output.open("w", encoding="utf-8") as stream:
                for case in input_cases:
                    expected = expected_by_id[case.case_id]
                    trace = Trace()
                    orchestrator = faulty if expected.get("fault_tool") else good
                    result = await orchestrator.run(case, trace)
                    trace.write(trace_root / (case.case_id + ".jsonl"))
                    stream.write(result.model_dump_json() + "\n")
                    stream.flush()
                    detail = score(expected, result, trace)
                    scored.append(detail)
                    if expected["status"] == "abstained":
                        abstentions.append(result.status == "abstained")
                    print(f"{case.case_id}: {result.status} (correct={detail['answer_correct']})", flush=True)
    n = len(scored)
    summary = {
        "evaluated_cases": n,
        "llm_model": settings.model,
        "answer_accuracy": rate(sum(row["answer_correct"] for row in scored), n),
        "correct_abstentions": sum(abstentions),
        "expected_abstentions": len(abstentions),
        "abstention_accuracy": rate(sum(abstentions), len(abstentions)),
        "sub_agent_accuracy": rate(sum(row["agent_choice_correct"] for row in scored), n),
        "tool_choice_accuracy": rate(sum(row["tool_choice_correct"] for row in scored), n),
        "citation_accuracy": rate(sum(row["citation_correct"] for row in scored), n),
        "required_citation_coverage": rate(sum(row["required_citations_found"] for row in scored),
                                           sum(row["required_citations"] for row in scored)),
        "cases": scored,
    }
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/cases.jsonl"))
    parser.add_argument("--expected", type=Path, default=Path("data/expected_answers.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    args = parser.parse_args()
    asyncio.run(evaluate(args.input, args.expected, args.output))
