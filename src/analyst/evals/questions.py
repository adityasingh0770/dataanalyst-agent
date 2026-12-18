"""Eval set: question + gold SQL. Gold SQL encodes the business definitions in
the agent's system prompt (revenue = quantity * unit_price on non-canceled orders).

tier 1 = single-table lookups, tier 2 = joins and aggregations,
tier 3 = multi-step comparisons that need a definition or a derived metric.
"""

REV = "SUM(oi.quantity * oi.unit_price)"
BASE = ("FROM order_items oi JOIN orders o USING (order_id) "
        "JOIN products p USING (product_id) WHERE o.status <> 'canceled'")

QUESTIONS: list[dict] = [
    # ---- tier 1 -----------------------------------------------------------
    dict(id="q01", tier=1, question="How many orders are there in total?",
         gold="SELECT COUNT(*) FROM orders"),
    dict(id="q02", tier=1, question="How many customers are from Maharashtra?",
         gold="SELECT COUNT(*) FROM customers WHERE state = 'Maharashtra'"),
    dict(id="q03", tier=1, question="How many products are there in each category?",
         gold="SELECT category, COUNT(*) FROM products GROUP BY 1"),
    dict(id="q04", tier=1, question="How many orders does each order status have?",
         gold="SELECT status, COUNT(*) FROM orders GROUP BY 1"),
    dict(id="q05", tier=1, question="Which payment method is used most often?",
         gold="SELECT payment_method FROM orders GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1"),
    dict(id="q06", tier=1, question="What is the average review rating across all reviews?",
         gold="SELECT AVG(rating) FROM reviews"),
    dict(id="q07", tier=1, question="How many orders were placed in 2024?",
         gold="SELECT COUNT(*) FROM orders WHERE year(order_date) = 2024"),
    dict(id="q08", tier=1, question="What is the name of the most expensive product?",
         gold="SELECT product_name FROM products ORDER BY price DESC LIMIT 1"),
    # ---- tier 2 -----------------------------------------------------------
    dict(id="q09", tier=2, question="What is the total revenue for each product category?",
         gold=f"SELECT p.category, {REV} {BASE} GROUP BY 1"),
    dict(id="q10", tier=2, question="Which category had the highest revenue in 2024?",
         gold=f"SELECT p.category {BASE} AND year(o.order_date) = 2024 GROUP BY 1 ORDER BY {REV} DESC LIMIT 1"),
    dict(id="q11", tier=2, question="What are the top 5 cities by number of orders?",
         gold="SELECT c.city FROM orders o JOIN customers c USING (customer_id) GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 5"),
    dict(id="q12", tier=2, question="What was the revenue in each month of 2024?",
         gold=f"SELECT date_trunc('month', o.order_date) m, {REV} {BASE} AND year(o.order_date) = 2024 GROUP BY 1"),
    dict(id="q13", tier=2, question="What is the average order value?",
         gold=f"SELECT {REV} / COUNT(DISTINCT o.order_id) {BASE}"),
    dict(id="q14", tier=2, question="What percentage of all orders were returned?",
         gold="SELECT 100.0 * COUNT(*) FILTER (WHERE status = 'returned') / COUNT(*) FROM orders"),
    dict(id="q15", tier=2, question="Which payment method has the highest average order value?",
         gold=f"SELECT payment_method FROM (SELECT o.payment_method, {REV} / COUNT(DISTINCT o.order_id) aov "
              f"FROM order_items oi JOIN orders o USING (order_id) WHERE o.status <> 'canceled' GROUP BY 1) "
              f"ORDER BY aov DESC LIMIT 1"),
    dict(id="q16", tier=2, question="How many customers placed more than one order?",
         gold="SELECT COUNT(*) FROM (SELECT customer_id FROM orders GROUP BY 1 HAVING COUNT(*) > 1)"),
    dict(id="q17", tier=2, question="Who are the top 3 customers by total spend? Give customer ids.",
         gold=f"SELECT o.customer_id {BASE.replace('JOIN products p USING (product_id) ', '')} GROUP BY 1 ORDER BY {REV} DESC LIMIT 3"),
    dict(id="q18", tier=2, question="What was the revenue in each quarter of 2024?",
         gold=f"SELECT quarter(o.order_date), {REV} {BASE} AND year(o.order_date) = 2024 GROUP BY 1"),
    dict(id="q19", tier=2, question="How many orders contained items from more than one category?",
         gold="SELECT COUNT(*) FROM (SELECT oi.order_id FROM order_items oi JOIN products p USING (product_id) "
              "GROUP BY 1 HAVING COUNT(DISTINCT p.category) > 1)"),
    dict(id="q20", tier=2,
         question="For each category, what is the average review rating of orders that contain at least one item from it?",
         gold="SELECT c.category, AVG(r.rating) FROM reviews r JOIN (SELECT DISTINCT oi.order_id, p.category "
              "FROM order_items oi JOIN products p USING (product_id)) c USING (order_id) GROUP BY 1"),
    # ---- tier 3 -----------------------------------------------------------
    dict(id="q21", tier=3,
         question="Which category had the biggest revenue drop from Q3 2024 to Q4 2024, and by how much?",
         gold=f"SELECT category, revenue_drop FROM (SELECT p.category, "
              f"{REV} FILTER (WHERE quarter(o.order_date) = 3) - {REV} FILTER (WHERE quarter(o.order_date) = 4) AS revenue_drop "
              f"{BASE} AND year(o.order_date) = 2024 GROUP BY 1) ORDER BY revenue_drop DESC LIMIT 1"),
    dict(id="q22", tier=3,
         question="Which category grew the most in revenue from 2023 to 2024, in absolute INR?",
         gold=f"SELECT category FROM (SELECT p.category, "
              f"{REV} FILTER (WHERE year(o.order_date) = 2024) - {REV} FILTER (WHERE year(o.order_date) = 2023) AS g "
              f"{BASE} GROUP BY 1) ORDER BY g DESC LIMIT 1"),
    dict(id="q23", tier=3, question="What was the total value of returned orders in 2024?",
         gold="SELECT SUM(oi.quantity * oi.unit_price) FROM order_items oi JOIN orders o USING (order_id) "
              "WHERE o.status = 'returned' AND year(o.order_date) = 2024"),
    dict(id="q24", tier=3,
         question="By what percentage did revenue change from November 2024 to December 2024?",
         gold=f"SELECT 100.0 * ({REV} FILTER (WHERE month(o.order_date) = 12) / {REV} FILTER (WHERE month(o.order_date) = 11) - 1) "
              f"{BASE} AND year(o.order_date) = 2024"),
]
