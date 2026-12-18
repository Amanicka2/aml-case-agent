"""Tool: an account's recent activity, up to the time of the case (never after)."""
from case_agent import config
from case_agent.db import query


def get_account_history(account_id: str, as_of: str, window_days: int = config.HISTORY_WINDOW_DAYS) -> dict:
    """Summary + most recent transactions for one account in the `window_days` before `as_of`."""
    window_days = max(1, min(int(window_days), 30))
    where = """(src_id = ? OR dst_id = ?)
               AND ts <= CAST(? AS TIMESTAMP)
               AND ts > CAST(? AS TIMESTAMP) - (? * INTERVAL 1 DAY)"""
    params = [account_id, account_id, as_of, as_of, window_days]
    stats = query(f"""
        SELECT count(*) FILTER (WHERE src_id = ?) AS sent_count,
               count(*) FILTER (WHERE dst_id = ?) AS received_count,
               count(DISTINCT dst_id) FILTER (WHERE src_id = ?) AS unique_receivers,
               count(DISTINCT src_id) FILTER (WHERE dst_id = ?) AS unique_senders,
               min(ts) AS first_seen_in_window
        FROM transactions WHERE {where}""", [account_id] * 4 + params)[0]
    if stats["sent_count"] + stats["received_count"] == 0:
        return {"account_id": account_id, "error": "no activity in this window"}
    recent = query(f"""
        SELECT ts, CASE WHEN src_id = ? THEN 'sent' ELSE 'received' END AS direction,
               CASE WHEN src_id = ? THEN dst_id ELSE src_id END AS counterparty,
               round(amount_paid, 2) AS amount, payment_currency AS currency, payment_format AS format
        FROM transactions WHERE {where}
        ORDER BY ts DESC LIMIT {config.MAX_ROWS}""", [account_id, account_id] + params)
    formats = query(f"""
        SELECT payment_format AS format, count(*) AS n FROM transactions WHERE {where}
        GROUP BY 1 ORDER BY 2 DESC""", params)
    return {
        "account_id": account_id,
        "window": f"{window_days} days up to {as_of}",
        **{k: (int(v) if k != "first_seen_in_window" else v) for k, v in stats.items()},
        "payment_formats": {f["format"]: int(f["n"]) for f in formats},
        "most_recent_transactions": recent,
    }
