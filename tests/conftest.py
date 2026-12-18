"""Test fixtures: a tiny fake transactions database with hand-made, known answers.

The real AML data isn't in the repo, so tests (and GitHub Actions) use this instead.
"""
import duckdb
import pytest

from case_agent import db

ROWS = [
    # tx_id, ts, src_id, dst_id, from_bank, to_bank, paid, pay_cur, received, recv_cur, format, label
    (1, "2022-09-01 09:00", "1_A", "2_B", 1, 2, 100.0, "US Dollar", 100.0, "US Dollar", "ACH", 0),
    (2, "2022-09-01 10:00", "1_A", "3_C", 1, 3, 200.0, "US Dollar", 200.0, "US Dollar", "ACH", 1),
    (3, "2022-09-01 11:00", "1_A", "4_D", 1, 4, 300.0, "Euro", 300.0, "Euro", "Wire", 1),
    (4, "2022-09-01 12:00", "2_B", "1_A", 2, 1, 50.0, "US Dollar", 50.0, "US Dollar", "Cheque", 0),
    (5, "2022-09-01 13:00", "2_B", "5_E", 2, 5, 75.0, "US Dollar", 75.0, "US Dollar", "ACH", 0),
    (6, "2022-09-05 09:00", "1_A", "2_B", 1, 2, 400.0, "US Dollar", 400.0, "US Dollar", "ACH", 1),  # the case
    (7, "2022-09-06 09:00", "1_A", "6_F", 1, 6, 999.0, "US Dollar", 999.0, "US Dollar", "ACH", 1),  # FUTURE
    (8, "2022-08-20 09:00", "1_A", "7_G", 1, 7, 10.0, "US Dollar", 10.0, "US Dollar", "Cash", 0),   # too old
]


@pytest.fixture(autouse=True)
def fake_db(tmp_path):
    path = tmp_path / "fake.duckdb"
    con = duckdb.connect(str(path))
    con.execute("""CREATE TABLE transactions (tx_id BIGINT, ts TIMESTAMP, src_id VARCHAR, dst_id VARCHAR,
        from_bank INT, to_bank INT, amount_paid DOUBLE, payment_currency VARCHAR, amount_received DOUBLE,
        receiving_currency VARCHAR, payment_format VARCHAR, is_laundering INT, split VARCHAR)""")
    con.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'test')", ROWS)
    con.close()
    db.connect(path)  # point the tools at the fake database
    yield path
    db._con = None
