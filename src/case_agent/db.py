"""Read-only access to the aml-detector DuckDB database.

The database contains the answer key (is_laundering). The agent must never see
it, otherwise it could just read the label instead of investigating. So every
query goes through SAFE_COLUMNS: tools can only return these columns.
"""
import duckdb

from case_agent import config

SAFE_COLUMNS = [
    "tx_id", "ts", "src_id", "dst_id", "from_bank", "to_bank",
    "amount_paid", "payment_currency", "amount_received", "receiving_currency", "payment_format",
]
FORBIDDEN_COLUMNS = {"is_laundering", "split"}

_con = None


def connect(db_path=None):
    """One shared read-only connection (opening DuckDB is the slow part)."""
    global _con
    if _con is None or db_path is not None:
        _con = duckdb.connect(str(db_path or config.DB_PATH), read_only=True)
    return _con


def query(sql, params=None):
    """Run a query and return a list of dicts. Refuses any query that mentions a label column."""
    lowered = sql.lower()
    for col in FORBIDDEN_COLUMNS:
        if col in lowered:
            raise PermissionError(f"tools may not read the column '{col}'")
    cur = connect().cursor()
    try:
        df = cur.execute(sql, params or []).df()
    finally:
        cur.close()
    for c in df.columns:
        if str(df[c].dtype).startswith("datetime"):
            df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M")
    return df.to_dict(orient="records")
