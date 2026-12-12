from unittest import IsolatedAsyncioTestCase

from app.config import Settings
from app.mcp_client import MCP
from app.schemas import Case
from app.shared_memory import Memory
from test_policy import facts


class MCPIntegration(IsolatedAsyncioTestCase):
    async def test_discover_and_call_all_business_tools_over_stdio(self):
        settings = Settings.load()
        async with MCP(settings) as mcp:
            self.assertEqual(len(mcp.tools), 9)
            self.assertEqual(len({id(tool.client) for tool in mcp.tools.values()}), 3)
            kb = await mcp.call("kb_search", {"query": "perishable milk kharab refund"})
            article_id = kb["articles"][0]["article_id"]
            article = await mcp.call("kb_get_article", {"article_id": article_id})
            self.assertEqual(article["article"]["article_id"], article_id)
            response = await mcp.call("order_get", {"order_id": "O1001"})
            order = response["order"]
            self.assertEqual(order["order_id"], "O1001")
            customer_id = order["customer_id"]
            result = await mcp.call("customer_get", {"customer_id": customer_id})
            self.assertEqual(result["customer"]["customer_id"], customer_id)
            orders = await mcp.call("orders_list", {"customer_id": customer_id})
            self.assertIn("O1001", [row["order_id"] for row in orders["orders"]])
            refunds = await mcp.call("refunds_list", {"customer_id": customer_id})
            self.assertIsInstance(refunds["refunds"], list)
            memory = Memory(Case.model_validate({
                "case_id": "wire-test",
                "input": {
                    "text": "Order O1001 arrived with both milk units damaged.",
                    "as_of": "2026-12-01T10:00:00+05:30",
                },
            }))
            memory.record("order_get", {"order_id": "O1001"}, response)
            memory.record("customer_get", {"customer_id": customer_id}, result)
            memory.record("refunds_list", {"customer_id": customer_id}, refunds)
            arguments = {"order_id": "O1001", "quantities": {"MLK": 2}}
            bound = memory.bind("compute_refund_amount", arguments)
            self.assertIs(type(bound["facts"]["items"][0]["perishable"]), bool)
            self.assertEqual((await mcp.call("compute_refund_amount", bound))["amount_inr"], "120.00")
            policy = {"facts": facts().model_dump(mode="json")}
            self.assertTrue((await mcp.call("check_refund_eligibility", policy))["eligible"])
            self.assertEqual((await mcp.call("compute_refund_amount", policy))["amount_inr"], "5100.00")
            self.assertTrue((await mcp.call("escalation_check", policy))["escalate"])
