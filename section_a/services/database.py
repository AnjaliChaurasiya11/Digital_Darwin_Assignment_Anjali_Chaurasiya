import sqlite3
from pathlib import Path


class CRM:
    def __init__(self, database: Path):
        self.database = database

    def select(self, statement: str, arguments: tuple) -> list[dict]:
        connection = sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)
        try:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(statement, arguments)]
        finally:
            connection.close()

    def customer(self, customer_id: str) -> dict | None:
        rows = self.select(
            "SELECT customer_id, name, tier, tier_valid_until FROM customers WHERE customer_id = ?",
            (customer_id,),
        )
        return rows[0] if rows else None

    def orders(self, customer_id: str) -> list[dict]:
        return self.select(
            "SELECT order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr "
            "FROM orders WHERE customer_id = ? ORDER BY delivered_at DESC, order_id",
            (customer_id,),
        )

    def order(self, order_id: str) -> dict | None:
        rows = self.select(
            "SELECT order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr "
            "FROM orders WHERE order_id = ?",
            (order_id,),
        )
        if not rows:
            return None
        items = self.select(
            "SELECT sku, name, perishable, qty, unit_price_inr "
            "FROM order_items WHERE order_id = ? ORDER BY sku",
            (order_id,),
        )
        return rows[0] | {"items": items}

    def refunds(self, customer_id: str) -> list[dict]:
        return self.select(
            "SELECT r.refund_id, r.order_id, r.amount_inr, r.created_at "
            "FROM refunds r JOIN orders o ON o.order_id = r.order_id "
            "WHERE o.customer_id = ? ORDER BY r.created_at DESC, r.refund_id",
            (customer_id,),
        )
