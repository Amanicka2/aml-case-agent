"""Tool: who an account sends money to and receives money from (its graph neighbors)."""
from case_agent import config
from case_agent.db import query


def get_neighbors(account_id: str, as_of: str, window_days: int = config.HISTORY_WINDOW_DAYS) -> dict:
    """1-hop counterparties in each direction, plus how busy each counterparty is (2nd hop)."""
    window_days = max(1, min(int(window_days), 30))
    win = "ts <= CAST(? AS TIMESTAMP) AND ts > CAST(? AS TIMESTAMP) - (? * INTERVAL 1 DAY)"
    win_t = win.replace("ts ", "t.ts ")
    wp = [as_of, as_of, window_days]

    def side(direction):
        me, other = ("src_id", "dst_id") if direction == "out" else ("dst_id", "src_id")
        rows = query(f"""
            WITH edges AS (
                -- one row per counterparty and currency, so we never add euros to yen
                SELECT {other} AS counterparty, payment_currency AS currency, count(*) AS n_tx,
                       round(sum(amount_paid), 2) AS total_amount
                FROM transactions WHERE {me} = ? AND {win} GROUP BY 1, 2
            ),
            busy AS (  -- 2nd hop: how many distinct accounts each counterparty deals with
                SELECT e.counterparty,
                       count(DISTINCT t.dst_id) FILTER (WHERE t.src_id = e.counterparty) AS cp_unique_receivers,
                       count(DISTINCT t.src_id) FILTER (WHERE t.dst_id = e.counterparty) AS cp_unique_senders
                FROM (SELECT DISTINCT counterparty FROM edges) e JOIN transactions t
                  ON (t.src_id = e.counterparty OR t.dst_id = e.counterparty) AND {win_t}
                GROUP BY 1
            )
            SELECT e.*, b.cp_unique_receivers, b.cp_unique_senders
            FROM edges e LEFT JOIN busy b USING (counterparty)
            ORDER BY n_tx DESC, total_amount DESC LIMIT {config.MAX_ROWS}
        """, [account_id] + wp + wp)
        total = query(f"SELECT count(DISTINCT {other}) AS n FROM transactions WHERE {me} = ? AND {win}",
                      [account_id] + wp)[0]["n"]
        return int(total), rows

    n_out, out_rows = side("out")
    n_in, in_rows = side("in")
    # Money that comes back: accounts that both receive from and send to this account (possible cycle).
    both = sorted({r["counterparty"] for r in out_rows} & {r["counterparty"] for r in in_rows})
    return {
        "account_id": account_id,
        "window": f"{window_days} days up to {as_of}",
        "num_accounts_paid": n_out,
        "num_accounts_paying_in": n_in,
        "accounts_paid": out_rows,
        "accounts_paying_in": in_rows,
        "accounts_on_both_sides": both,
    }
