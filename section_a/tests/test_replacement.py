import sqlite3
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from app.config import Settings
from app.mcp_client import MCP


class ReplacementDataIntegration(IsolatedAsyncioTestCase):
    async def test_exact_schema_and_alternate_documents_through_stdio(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            data = root / "dataset with spaces.sqlite"
            db = sqlite3.connect(data)
            try:
                with db:
                    db.executescript("""
                        CREATE TABLE customers(customer_id TEXT, name TEXT, tier TEXT, tier_valid_until TEXT);
                        CREATE TABLE orders(order_id TEXT, customer_id TEXT, delivered_at TEXT, status TEXT,
                                            coupon_inr REAL, delivery_fee_inr REAL);
                        CREATE TABLE order_items(order_id TEXT, sku TEXT, name TEXT, perishable INTEGER,
                                                 qty INTEGER, unit_price_inr REAL);
                        CREATE TABLE refunds(refund_id TEXT, order_id TEXT, amount_inr REAL, created_at TEXT);
                        INSERT INTO customers VALUES ('ALT-C1','Replacement Customer','silver',NULL);
                        INSERT INTO orders VALUES ('ALT-O1','ALT-C1','2026-11-30T10:00:00+05:30','delivered',20,10);
                        INSERT INTO order_items VALUES ('ALT-O1','ALT-Z7','Wholegrain Flour',0,1,120);
                        INSERT INTO refunds VALUES ('ALT-R1','ALT-O1',30,'2026-12-01T09:00:00+05:30');
                    """)
            finally:
                db.close()
            documents = root / "other KB"
            documents.mkdir()
            (documents / "KB-401.md").write_text(
                "# Alternate article\nWholegrain flour support.", encoding="utf-8"
            )
            settings = replace(Settings.load(), database=data, documents=documents)
            async with MCP(settings) as tools:
                matches = await tools.call("kb_search", {"query": "Wholegrain flour"})
                self.assertEqual([row["article_id"] for row in matches["articles"]], ["KB-401"])
                article = await tools.call("kb_get_article", {"article_id": "KB-401"})
                self.assertTrue(article["article"]["text"].endswith("flour support."))
                order = await tools.call("order_get", {"order_id": "ALT-O1"})
                self.assertEqual(order["order"]["items"][0]["sku"], "ALT-Z7")
                self.assertIsNone((await tools.call("order_get", {"order_id": "O1001"}))["order"])
                customer = await tools.call("customer_get", {"customer_id": "ALT-C1"})
                self.assertEqual(customer["customer"]["name"], "Replacement Customer")
                refunds = await tools.call("refunds_list", {"customer_id": "ALT-C1"})
                self.assertEqual([row["refund_id"] for row in refunds["refunds"]], ["ALT-R1"])
