"""Build reproducible synthetic Saathi Mart data and controlled evaluation fixtures."""

import argparse
import json
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from fixture_content import ARTICLES, evaluation_rows


SEED = 20261201
AS_OF = datetime.fromisoformat("2026-12-01T10:00:00+05:30")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data"

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('gold', 'silver', 'standard')),
    tier_valid_until TEXT NOT NULL
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    delivered_at TEXT,
    status TEXT NOT NULL,
    coupon_inr REAL NOT NULL CHECK (coupon_inr >= 0),
    delivery_fee_inr REAL NOT NULL CHECK (delivery_fee_inr >= 0)
);
CREATE TABLE order_items (
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    sku TEXT NOT NULL,
    name TEXT NOT NULL,
    perishable INTEGER NOT NULL CHECK (perishable IN (0, 1)),
    qty INTEGER NOT NULL CHECK (qty > 0),
    unit_price_inr REAL NOT NULL CHECK (unit_price_inr >= 0),
    PRIMARY KEY (order_id, sku)
);
CREATE TABLE refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    amount_inr REAL NOT NULL CHECK (amount_inr > 0),
    created_at TEXT NOT NULL
);
CREATE INDEX orders_customer ON orders(customer_id);
CREATE INDEX refunds_order_time ON refunds(order_id, created_at);
"""

PRODUCTS = {
    "MLK": ("Amul Milk", 1, 60),
    "DAL": ("Toor Dal", 0, 180),
    "APL": ("Apples", 1, 100),
    "RIC": ("Basmati Rice", 0, 300),
    "CRT": ("Carrots", 1, 50),
    "OIL": ("Sunflower Oil", 0, 220),
    "DHI": ("Fresh Dahi", 1, 75),
    "BOX": ("Celebration Pantry Box", 0, 5300),
    "TEA": ("Assam Tea", 0, 320),
    "PNR": ("Fresh Paneer", 1, 110),
    "BOX-L": ("Bulk Pantry Box", 0, 5200),
    "OAT": ("Rolled Oats", 0, 230),
}


def stamp(dt):
    return dt.isoformat(timespec="seconds")


def line(order_id, sku, qty):
    name, perishable, price = PRODUCTS[sku]
    return order_id, sku, name, perishable, qty, price


def controlled_rows():
    customers = []
    orders = []
    items = []
    refunds = []
    # A one-second offset after both cutoffs makes those claims ineligible.
    scenarios = {
        1: (24, 0, 0, [("MLK", 2)]),
        2: (48 + 1 / 3600, 0, 0, [("MLK", 1)]),
        3: (48, 0, 0, [("PNR", 1)]),
        4: (6 * 24, 0, 0, [("DAL", 1)]),
        5: (7 * 24 + 1 / 3600, 0, 0, [("OIL", 1)]),
        6: (7 * 24, 0, 0, [("TEA", 1)]),
        7: (24, 40, 35, [("APL", 1), ("RIC", 1)]),
        8: (24, 54, 35, [("MLK", 1), ("DAL", 1)]),
        9: (24, 50, 35, [("CRT", 4), ("RIC", 1)]),
        10: (12, 0, 0, [("DHI", 2)]),
        11: (12, 0, 0, [("DHI", 1)]),
        12: (24, 100, 0, [("BOX", 1)]),
        13: (24, 200, 0, [("BOX-L", 1)]),
        14: (24, 0, 0, [("PNR", 1)]),
        15: (24, 0, 0, [("DAL", 1)]),
        16: (48, 0, 0, [("RIC", 1)]),
        17: (21.25, 0, 25, [("OAT", 1)]),
        20: (24, 0, 0, [("MLK", 1)]),
    }
    for number, (hours, coupon, fee, products) in scenarios.items():
        cid, oid = f"C{1000 + number}", f"O{1000 + number}"
        tier = "gold" if number in {10, 11, 12, 14} else "standard"
        validity = {10: AS_OF, 11: AS_OF - timedelta(seconds=1)}.get(number, AS_OF + timedelta(days=30))
        customers.append((cid, f"Fixture Customer {number:02d}", tier, stamp(validity)))
        orders.append((oid, cid, stamp(AS_OF - timedelta(hours=hours)), "delivered", coupon, fee))
        items.extend(line(oid, sku, qty) for sku, qty in products)

    history = {
        14: [timedelta(days=30), timedelta(days=20), timedelta(days=5)],
        15: [timedelta(days=30, seconds=1), timedelta(days=34), timedelta(days=41), timedelta(seconds=-1)],
    }
    for number, age_list in history.items():
        for index, age in enumerate(age_list):
            oid = f"O{2000 + number + 100 * index}"
            refund_at = AS_OF - age
            delivered_at = min(AS_OF, refund_at) - timedelta(hours=1)
            orders.append((oid, f"C{1000 + number}", stamp(delivered_at), "delivered", 0, 0))
            items.append(line(oid, "DAL", 1))
            refunds.append((f"R{2000 + number + 100 * index}", oid, 54, stamp(refund_at)))
    refunds.append(("R1016", "O1016", 80, stamp(AS_OF - timedelta(days=1))))
    return customers, orders, items, refunds


def background_rows(rng):
    customers = []
    orders = []
    items = []
    refunds = []
    for number in range(100):
        cid = f"C{3000 + number}"
        tier = rng.choice(("gold", "silver", "standard", "standard"))
        validity = AS_OF + timedelta(days=rng.randint(-60, 360))
        customers.append((cid, f"Synthetic Customer {number + 1:03d}", tier, stamp(validity)))
        for sequence in range(2):
            oid = f"O{3000 + 2 * number + sequence}"
            age = timedelta(hours=rng.randint(6, 60 * 24))
            status = rng.choices(("delivered", "in_transit", "cancelled"), weights=(86, 9, 5))[0]
            delivered_at = AS_OF - age if status == "delivered" else None
            basket = rng.sample(tuple(PRODUCTS), rng.randint(2, 4))
            order_lines = [line(oid, sku, rng.randint(1, 3)) for sku in basket]
            gross = sum(qty * price for _, _, _, _, qty, price in order_lines)
            coupon = min(gross * 0.2, rng.choice((0, 0, 25, 50, 75, 100)))
            delivery_fee = rng.choice((0, 25, 35, 49))
            orders.append((oid, cid, stamp(delivered_at) if delivered_at else None, status, coupon, delivery_fee))
            items.extend(order_lines)
            if delivered_at and rng.random() < 0.57:
                amount = min(round(gross * rng.uniform(0.06, 0.33), 2), gross - coupon)
                created_at = delivered_at + timedelta(hours=2)
                refunds.append((f"R{3000 + 2 * number + sequence}", oid, amount, stamp(created_at)))
    return customers, orders, items, refunds


def write_database(path):
    fixtures = controlled_rows()
    background = background_rows(random.Random(SEED))
    inserts = (("customers", 4), ("orders", 6), ("order_items", 6), ("refunds", 4))
    with TemporaryDirectory(dir=path.parent) as scratch_dir:
        staged = Path(scratch_dir) / path.name
        connection = sqlite3.connect(staged)
        try:
            with connection:
                connection.executescript(SCHEMA)
                for (table, column_count), fixed, random_rows in zip(inserts, fixtures, background):
                    placeholders = ",".join("?" for _ in range(column_count))
                    # Table names and placeholder counts come from the constant above.
                    connection.executemany(f"INSERT INTO {table} VALUES ({placeholders})", fixed + random_rows)
                if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ValueError("Generated data has a foreign-key violation")
        finally:
            connection.close()
        staged.replace(path)


def write_jsonl(path, records):
    serialized = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records)
    path.write_text(serialized, encoding="utf-8", newline="\n")


def generate(output_dir):
    output_dir.mkdir(exist_ok=True, parents=True)
    docs = output_dir / "docs"
    docs.mkdir(exist_ok=True)
    write_database(output_dir / "saathi_mart.db")
    for index, (title, text) in enumerate(ARTICLES, 1):
        (docs / f"KB-{index:03d}.md").write_text(f"# {title}\n\n{text}\n", encoding="utf-8", newline="\n")
    cases, expected = evaluation_rows(stamp(AS_OF))
    write_jsonl(output_dir / "cases.jsonl", cases)
    write_jsonl(output_dir / "expected_answers.jsonl", expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    generate(args.output_dir)
    print(f"Wrote Saathi Mart database, {len(ARTICLES)} help articles and 20 evaluation cases to {args.output_dir}")


if __name__ == "__main__":
    main()
