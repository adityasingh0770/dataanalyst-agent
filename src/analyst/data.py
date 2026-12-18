"""Build a deterministic synthetic e-commerce dataset in DuckDB.

Synthetic on purpose: no download or login needed, anyone can reproduce your
demo, and the data has planted patterns so eval questions have known answers:

* Fashion orders collapse from Oct 2024 (the "biggest drop" question).
* Electronics spikes in Nov/Dec (festive season); Home & Garden peaks Mar-May.
* Fashion has a much higher return rate; Home & Garden has lower ratings.

Run:  python -m analyst.data [--force]
"""
from __future__ import annotations

import argparse
import bisect
import random
from datetime import date, timedelta

import duckdb
import pandas as pd

from .config import DB_PATH

SEED = 42
N_CUSTOMERS = 3000
PRODUCTS_PER_CATEGORY = 30

# category -> (min_price, max_price) in INR
CATEGORIES: dict[str, tuple[int, int]] = {
    "Electronics": (3000, 90000),
    "Fashion": (500, 6000),
    "Home & Garden": (400, 15000),
    "Beauty": (150, 3000),
    "Sports": (400, 12000),
    "Books": (150, 1200),
}
BASE_WEIGHTS = {
    "Electronics": 0.24, "Fashion": 0.26, "Home & Garden": 0.16,
    "Beauty": 0.12, "Sports": 0.12, "Books": 0.10,
}
LOCATIONS = [
    ("Maharashtra", "Mumbai"), ("Maharashtra", "Pune"), ("Karnataka", "Bengaluru"),
    ("Delhi", "New Delhi"), ("Tamil Nadu", "Chennai"), ("Telangana", "Hyderabad"),
    ("West Bengal", "Kolkata"), ("Gujarat", "Ahmedabad"), ("Rajasthan", "Jaipur"),
    ("Uttar Pradesh", "Lucknow"),
]
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking"]
START, END = date(2023, 1, 1), date(2024, 12, 31)


def _weights(year: int, month: int) -> dict[str, float]:
    w = dict(BASE_WEIGHTS)
    if month in (11, 12):
        w["Electronics"] *= 1.6
    if month in (3, 4, 5):
        w["Home & Garden"] *= 1.5
    if (year, month) >= (2024, 10):
        w["Fashion"] *= 0.35
    return w


def _months():
    y, m = START.year, START.month
    while (y, m) <= (END.year, END.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def _days_in_month(y: int, m: int) -> int:
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return (nxt - date(y, m, 1)).days


def generate() -> dict[str, pd.DataFrame]:
    rng = random.Random(SEED)

    # customers
    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        state, city = rng.choice(LOCATIONS)
        signup = date(2022, 6, 1) + timedelta(days=rng.randrange(0, 940))
        customers.append((cid, city, state, signup))
    customers.sort(key=lambda c: c[3])
    signup_dates = [c[3] for c in customers]

    # products
    products, by_cat = [], {c: [] for c in CATEGORIES}
    pid = 1
    for cat, (lo, hi) in CATEGORIES.items():
        for i in range(1, PRODUCTS_PER_CATEGORY + 1):
            price = round(rng.uniform(lo, hi), 2)
            products.append((pid, f"{cat} item {i}", cat, price))
            by_cat[cat].append((pid, price))
            pid += 1

    orders, items, reviews = [], [], []
    oid, rid = 1, 1
    for idx, (y, m) in enumerate(_months()):
        w = _weights(y, m)
        cats, probs = list(w), list(w.values())
        n_orders = int(450 + 12 * idx + rng.randint(-25, 25))
        for _ in range(n_orders):
            d = date(y, m, rng.randint(1, _days_in_month(y, m)))
            eligible = bisect.bisect_right(signup_dates, d)
            cust = customers[rng.randrange(eligible)]
            order_cats = []
            for _ in range(rng.choice([1, 1, 1, 2, 2, 3])):
                cat = rng.choices(cats, probs)[0]
                p_id, price = rng.choice(by_cat[cat])
                qty = rng.choices([1, 2, 3], [0.85, 0.12, 0.03])[0]
                unit = round(price * rng.choice([1, 1, 1, 0.9, 0.85]), 2)
                items.append((oid, p_id, qty, unit))
                order_cats.append(cat)

            p_return = 0.16 if "Fashion" in order_cats else 0.03
            roll = rng.random()
            if roll < 0.05:
                status = "canceled"
            elif roll < 0.05 + p_return:
                status = "returned"
            elif roll < 0.10 + p_return:
                status = "shipped"
            else:
                status = "delivered"
            orders.append((oid, cust[0], d, status, rng.choice(PAYMENT_METHODS)))

            if status in ("delivered", "returned") and rng.random() < 0.6:
                mean = 3.3 if order_cats[0] == "Home & Garden" else 4.2
                if status == "returned":
                    mean -= 1.2
                rating = max(1, min(5, round(rng.gauss(mean, 0.9))))
                reviews.append((rid, oid, rating, d + timedelta(days=rng.randint(3, 20))))
                rid += 1
            oid += 1

    return {
        "customers": pd.DataFrame(customers, columns=["customer_id", "city", "state", "signup_date"]),
        "products": pd.DataFrame(products, columns=["product_id", "product_name", "category", "price"]),
        "orders": pd.DataFrame(orders, columns=["order_id", "customer_id", "order_date", "status", "payment_method"]),
        "order_items": pd.DataFrame(items, columns=["order_id", "product_id", "quantity", "unit_price"]),
        "reviews": pd.DataFrame(reviews, columns=["review_id", "order_id", "rating", "review_date"]),
    }


SCHEMA_SQL = """
CREATE TABLE customers   (customer_id INTEGER PRIMARY KEY, city VARCHAR, state VARCHAR, signup_date DATE);
CREATE TABLE products    (product_id INTEGER PRIMARY KEY, product_name VARCHAR, category VARCHAR, price DECIMAL(12,2));
CREATE TABLE orders      (order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date DATE, status VARCHAR, payment_method VARCHAR);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price DECIMAL(12,2));
CREATE TABLE reviews     (review_id INTEGER PRIMARY KEY, order_id INTEGER, rating INTEGER, review_date DATE);
"""


def build(path=DB_PATH, force: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not force:
            return
        path.unlink()
    frames = generate()
    con = duckdb.connect(str(path))
    try:
        con.execute(SCHEMA_SQL)
        for name, df in frames.items():
            con.register("df_in", df)
            con.execute(f"INSERT INTO {name} SELECT * FROM df_in")
            con.unregister("df_in")
        con.execute("CHECKPOINT")
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rebuild even if the DB exists")
    args = ap.parse_args()
    build(force=args.force)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    for (t,) in con.execute("SELECT table_name FROM information_schema.tables ORDER BY 1").fetchall():
        print(f"{t:12s} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>7} rows")
    con.close()


if __name__ == "__main__":
    main()
