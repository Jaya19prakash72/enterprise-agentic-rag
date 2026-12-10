import sqlite3
import os

os.makedirs("data", exist_ok=True)
conn = sqlite3.connect("data/company_sales.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS quarterly_revenue (
    id INTEGER PRIMARY KEY,
    quarter TEXT,
    region TEXT,
    product_line TEXT,
    revenue_usd REAL,
    growth_pct REAL
)
""")

sample_rows = [
    ("Q1-2026", "APAC", "AI Cloud Suite", 1450000.0, 18.5),
    ("Q1-2026", "EMEA", "AI Cloud Suite", 1120000.0, 12.0),
    ("Q2-2026", "APAC", "AI Cloud Suite", 1780000.0, 22.7),
    ("Q2-2026", "NA", "Enterprise Security", 2100000.0, 15.4),
]

cursor.executemany(
    "INSERT INTO quarterly_revenue (quarter, region, product_line, revenue_usd, growth_pct) VALUES (?, ?, ?, ?, ?)",
    sample_rows,
)
conn.commit()
conn.close()
print("SQLite database created at data/company_sales.db")