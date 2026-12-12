from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP

from pydantic import BaseModel, ConfigDict, Field, model_validator

PAISE = Decimal("0.01")


def timestamp(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.utcoffset() is None:
        raise ValueError("An ISO 8601 timestamp with UTC offset is required.")
    return value


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str
    perishable: bool
    qty: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0, allow_inf_nan=False)


class PolicyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    as_of: str
    delivered_at: str | None
    items: list[Item] = Field(min_length=1)
    quantities: dict[str, int]
    coupon: Decimal = Field(ge=0, allow_inf_nan=False)
    delivery_fee: Decimal = Field(ge=0, allow_inf_nan=False)
    tier: str
    tier_valid_until: str | None
    order_refund_dates: list[str]
    customer_refund_dates: list[str]

    @model_validator(mode="after")
    def validate_order(self):
        timestamp(self.as_of)
        by_sku = {item.sku: item for item in self.items}
        if len(by_sku) != len(self.items):
            raise ValueError("The order has repeated SKUs with ambiguous quantities.")
        if not self.quantities or any(
            sku not in by_sku or not 0 < count <= by_sku[sku].qty
            for sku, count in self.quantities.items()
        ):
            raise ValueError("Claim quantities must identify valid order units.")
        if self.coupon > sum(item.qty * item.unit_price for item in self.items):
            raise ValueError("Order coupon exceeds the gross value.")
        return self


def eligibility(data: PolicyInput) -> dict:
    if data.delivered_at is None:
        return {"eligible": False, "unknown": True, "reason": "delivery time unavailable"}
    now = timestamp(data.as_of)
    try:
        delivered = timestamp(data.delivered_at)
    except ValueError:
        return {"eligible": False, "unknown": True, "reason": "invalid delivery time"}
    age = now - delivered
    if age.total_seconds() < 0:
        return {"eligible": False, "unknown": True, "reason": "delivery time follows request time"}
    allowed = {
        item.sku: data.quantities[item.sku]
        for item in data.items
        if item.sku in data.quantities
        and age <= timedelta(hours=48 if item.perishable else 168)
    }
    return {
        "eligible": bool(allowed),
        "unknown": False,
        "eligible_quantities": allowed,
        "reason": "eligible units found" if allowed else "refund window passed",
    }


def amount(data: PolicyInput) -> dict:
    decision = eligibility(data)
    if decision["unknown"] or not decision["eligible"]:
        return decision | {"amount_inr": None}
    now = timestamp(data.as_of)
    if any(timestamp(date) < now for date in data.order_refund_dates):
        return decision | {
            "unknown": True,
            "amount_inr": None,
            "reason": "previous refunds lack item and fee detail",
        }
    allowed = decision["eligible_quantities"]
    gross = sum(item.qty * item.unit_price for item in data.items)
    # Define an unambiguous amount even for a free order with a delivery fee.
    eligible_gross = sum(item.unit_price * allowed.get(item.sku, 0) for item in data.items)
    net = eligible_gross * (gross - data.coupon) / gross if gross else Decimal(0)
    whole = all(allowed.get(item.sku) == item.qty for item in data.items)
    if whole:
        net += data.delivery_fee
    return decision | {
        "eligible_gross_inr": str(eligible_gross),
        "amount_inr": str(net.quantize(PAISE, rounding=ROUND_HALF_UP)),
        "delivery_fee_included": whole,
        "partially_eligible": allowed != data.quantities,
    }


def escalation(data: PolicyInput) -> dict:
    result = amount(data)
    now = timestamp(data.as_of)
    recent = sum(
        now - timedelta(days=30) <= timestamp(date) < now
        for date in data.customer_refund_dates
    )
    threshold = result["amount_inr"] is not None and Decimal(result["amount_inr"]) > 5000
    escalates = threshold or recent >= 3
    valid_gold = (
        data.tier == "gold"
        and data.tier_valid_until is not None
        and timestamp(data.tier_valid_until) >= now
    )
    return {
        "escalate": escalates,
        "above_net_threshold": threshold,
        "recent_prior_refunds": recent,
        "wallet": bool(valid_gold and result["eligible"] and not result["unknown"] and not escalates),
    }
