"""Tool: look up the transaction being investigated."""
from case_agent.db import SAFE_COLUMNS, query


def get_transaction(tx_id: int) -> dict:
    """Basic facts about one transaction: when, who paid whom, how much, and how."""
    rows = query(f"SELECT {', '.join(SAFE_COLUMNS)} FROM transactions WHERE tx_id = ?", [int(tx_id)])
    if not rows:
        return {"error": f"no transaction with tx_id {tx_id}"}
    r = rows[0]
    return {
        "tx_id": r["tx_id"],
        "time": r["ts"],
        "sender_account": r["src_id"],
        "receiver_account": r["dst_id"],
        "amount_paid": round(float(r["amount_paid"]), 2),
        "payment_currency": r["payment_currency"],
        "amount_received": round(float(r["amount_received"]), 2),
        "receiving_currency": r["receiving_currency"],
        "payment_format": r["payment_format"],
        "cross_bank": r["from_bank"] != r["to_bank"],
    }
