import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

from app.llm_client import BudgetExceeded, CallBudget
from app.orchestrator import Orchestrator, ToolFailure
from app.run import cases
from app.schemas import Case, ToolCall
from app.shared_memory import Memory
from app.tracing import Trace


class BudgetTests(TestCase):
    def test_tenth_reservation_allowed_eleventh_blocked(self):
        budget = CallBudget()
        for _ in range(10):
            budget.reserve()
        with self.assertRaises(BudgetExceeded):
            budget.reserve()
        self.assertEqual(budget.used, 10)

    def test_order_ownership_disagreement_excludes_record(self):
        case = Case.model_validate({
            "case_id": "ownership",
            "input": {"text": "My customer ID is C123. Please check order O456."},
        })
        memory = Memory(case)
        returned = memory.record("order_get", {"order_id": "O456"}, {
            "order": {"order_id": "O456", "customer_id": "C789"},
        })
        self.assertIsNone(returned["order"])
        self.assertEqual(memory.orders, {})
        self.assertEqual(memory.evidence, {})
        self.assertEqual(memory.missing_orders, {"O456"})


class BrokenTool:
    def __init__(self):
        self.invoked = []

    async def call(self, name, arguments):
        self.invoked.append((name, arguments))
        raise RuntimeError("Synthetic fault from injected test transport.")


class ReliabilityTests(IsolatedAsyncioTestCase):
    async def test_failed_tool_retried_once_and_case_isolated(self):
        case = Case.model_validate({"case_id": "test", "input": {"text": "Order O123 was damaged."}})
        trace = Trace()
        transport = BrokenTool()
        agent = Orchestrator(None, transport)
        call = ToolCall(name="order_get", arguments={"order_id": "O123"})
        memory = Memory(case)
        with self.assertRaises(ToolFailure):
            await agent.read_tool("account_agent", call, memory, trace)
        self.assertEqual(transport.invoked, [("order_get", {"order_id": "O123"})] * 2)
        self.assertEqual([row["event"] for row in trace.events], ["tool_call", "tool_result"] * 2)
        self.assertEqual([row["status"] for row in trace.events if row["event"] == "tool_result"], ["error"] * 2)
        self.assertEqual(memory.evidence, {})

    async def test_invalid_rows_do_not_prevent_later_valid_case(self):
        class UnavailableModel:
            async def request(self, budget, schema, prompt, context):
                from app.llm_client import ModelError

                budget.reserve()
                raise ModelError("Synthetic failure from injected test model.")

        agent = Orchestrator(UnavailableModel(), None)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "input.jsonl"
            valid = {"case_id": "Case_03", "input": {"text": "Where is my order?"}}
            path.write_text("invalid JSON\n" + json.dumps(valid) + "\n" + json.dumps(valid) + "\n", encoding="utf-8")
            results = [result async for result, _ in cases(path, agent)]
        self.assertEqual([row.case_id for row in results], ["invalid-row-1", "Case_03", "invalid-row-3"])
        self.assertEqual([row.status for row in results], ["abstained"] * 3)
