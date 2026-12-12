import re
from dataclasses import dataclass, field

from app.schemas import Case
from services.refund_calculator import timestamp

POLICY_TOOLS = {"check_refund_eligibility", "compute_refund_amount", "escalation_check"}


@dataclass
class Memory:
    case: Case
    notes: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    orders: dict = field(default_factory=dict)
    customers: dict = field(default_factory=dict)
    histories: dict = field(default_factory=dict)
    policies: dict = field(default_factory=dict)
    searches: list = field(default_factory=list)
    missing_orders: set = field(default_factory=set)

    def exact_reference(self, identifier: str) -> bool:
        return re.search(
            r"(?<![\w-])" + re.escape(identifier) + r"(?![\w-])",
            self.case.input.text, re.IGNORECASE,
        ) is not None

    def _same_customer(self, customer_id: str) -> bool:
        explicitly_claimed = re.findall(
            r"(?i)\b(?:customer(?:\s+id)?(?:\s+is)?\s*[:#]?|i\s+am|i['’]m)\s+"
            r"([A-Z][-\w]*\d[-\w]*)\b", self.case.input.text,
        )
        return not explicitly_claimed or all(customer_id.casefold() == key.casefold() for key in explicitly_claimed)

    def _justified_customer(self, customer_id: str) -> bool:
        return self._same_customer(customer_id) and (
            self.exact_reference(customer_id) or any(
                order["customer_id"] == customer_id for order in self.orders.values()
            )
        )

    def bind(self, name: str, args: dict) -> dict:
        if name == "order_get":
            order_id = args.get("order_id")
            if not isinstance(order_id, str) or not (self.exact_reference(order_id) or f"orders:{order_id}" in self.evidence):
                raise ValueError("Order ID needs evidence from the case or a customer order list.")
        if name in {"customer_get", "orders_list", "refunds_list"}:
            customer_id = args.get("customer_id")
            if not isinstance(customer_id, str) or not self._justified_customer(customer_id):
                raise ValueError("Customer ID is unverified or inconsistent with the case.")
        if name not in POLICY_TOOLS:
            return args
        if set(args) != {"order_id", "quantities"} or not isinstance(args["quantities"], dict):
            raise ValueError("Policy actions accept only order_id and quantities.")
        if any(not isinstance(sku, str) or type(value) is not int for sku, value in args["quantities"].items()):
            raise ValueError("Claim quantities must be positive integer counts keyed by verified SKU.")
        if not isinstance(args["order_id"], str):
            raise ValueError("Order IDs are strings.")
        order = self.orders[args["order_id"]]
        owner = order["customer_id"]
        customer = self.customers[owner]
        history = self.histories[owner]
        return {"facts": {
            "as_of": self.case.input.as_of,
            "delivered_at": order["delivered_at"],
            "items": [
                {"sku": record["sku"], "perishable": as_perishable(record["perishable"]),
                 "qty": record["qty"], "unit_price": str(record["unit_price_inr"])}
                for record in order["items"]
            ],
            "quantities": args["quantities"],
            "coupon": str(order["coupon_inr"]),
            "delivery_fee": str(order["delivery_fee_inr"]),
            "tier": customer["tier"],
            "tier_valid_until": customer["tier_valid_until"],
            "order_refund_dates": [row["created_at"] for row in history if row["order_id"] == order["order_id"]],
            "customer_refund_dates": [row["created_at"] for row in history],
        }}

    def record(self, name: str, arguments: dict, result: dict) -> dict:
        if name == "kb_search":
            self.searches = result["articles"]
        if name == "kb_get_article" and (article := result["article"]):
            self.evidence[article["article_id"]] = article
        if name == "customer_get" and (customer := result["customer"]):
            self.customers[customer["customer_id"]] = customer
            self.evidence["customers:" + customer["customer_id"]] = customer
        if name == "order_get":
            order = result["order"]
            if not order or not self._same_customer(order["customer_id"]):
                self.missing_orders.add(arguments["order_id"])
                return {"order": None, "reason": "order could not be verified for this customer"}
            self.orders[order["order_id"]] = order
            self.evidence["orders:" + order["order_id"]] = order
        if name == "orders_list":
            for order in result["orders"]:
                self.evidence["orders:" + order["order_id"]] = order
        if name == "refunds_list":
            as_of = timestamp(self.case.input.as_of)
            past = [row for row in result["refunds"] if timestamp(row["created_at"]) < as_of]
            self.histories[arguments["customer_id"]] = past
            for row in past:
                self.evidence["refunds:" + row["refund_id"]] = row
            return {"refunds": past}
        if name in POLICY_TOOLS:
            key = (arguments["order_id"], tuple(sorted(arguments["quantities"].items())))
            self.policies.setdefault(key, {})[name] = result
        return result

    def account_complete(self) -> bool:
        return bool(self.orders) and all(
            order["customer_id"] in self.customers and order["customer_id"] in self.histories
            for order in self.orders.values()
        )

    def policy_context(self) -> dict:
        return {
            "case": self.case.input.model_dump(),
            "verified_orders": [
                {"order_id": order_id, "items": [
                    {"sku": item["sku"], "name": item["name"], "purchased": item["qty"]}
                    for item in order["items"]
                ]}
                for order_id, order in self.orders.items()
                if order["customer_id"] in self.customers and order["customer_id"] in self.histories
            ],
            "policy_checks": [
                {
                    "order_id": order_id,
                    "quantities": dict(quantities),
                    "finished": sorted(results),
                    "remaining": sorted(POLICY_TOOLS - results.keys()),
                }
                for (order_id, quantities), results in self.policies.items()
            ],
        }

    def model_context(self) -> dict:
        return {
            "case": self.case.input.model_dump(),
            "notes": self.notes,
            "records": self.evidence,
            "search_results": self.searches,
            "verified_history_customers": list(self.histories),
            "verified_orders": list(self.orders),
            "unverified_order_ids": sorted(self.missing_orders),
            "policy_results": [
                {"order_id": order_id, "quantities": dict(qty), "decisions": decisions}
                for (order_id, qty), decisions in self.policies.items()
            ],
        }


def as_perishable(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("CRM perishable must be SQLite integer 0 or 1.")
    return bool(value)
