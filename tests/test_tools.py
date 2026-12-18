"""Hand-checked answers for the investigation tools on the fake database."""
from case_agent.tools.history import get_account_history
from case_agent.tools.neighbors import get_neighbors
from case_agent.tools.transaction import get_transaction

CASE_TIME = "2022-09-05 09:00"  # tx 6


def test_get_transaction_has_no_label():
    tx = get_transaction(6)
    assert tx["sender_account"] == "1_A" and tx["receiver_account"] == "2_B"
    assert tx["amount_paid"] == 400.0 and tx["payment_format"] == "ACH"
    assert "is_laundering" not in tx and "split" not in tx


def test_missing_transaction_returns_error():
    assert "error" in get_transaction(999)


def test_history_counts_and_window():
    h = get_account_history("1_A", CASE_TIME, window_days=7)
    # 7-day window: tx 1, 2, 3, 6 sent and tx 4 received. tx 8 is too old, tx 7 is in the future.
    assert h["sent_count"] == 4 and h["received_count"] == 1
    assert h["unique_receivers"] == 3 and h["unique_senders"] == 1
    assert h["payment_formats"] == {"ACH": 3, "Wire": 1, "Cheque": 1}


def test_history_never_sees_the_future():
    h = get_account_history("1_A", CASE_TIME, window_days=30)
    counterparties = {t["counterparty"] for t in h["most_recent_transactions"]}
    assert "6_F" not in counterparties  # tx 7 happens after the case
    assert "7_G" in counterparties      # tx 8 is old but inside 30 days


def test_neighbors_sides_and_cycle_hint():
    n = get_neighbors("1_A", CASE_TIME)
    assert n["num_accounts_paid"] == 3 and n["num_accounts_paying_in"] == 1
    assert n["accounts_on_both_sides"] == ["2_B"]  # A pays B and B pays A


def test_neighbors_never_mix_currencies():
    rows = get_neighbors("1_A", CASE_TIME)["accounts_paid"]
    d = [r for r in rows if r["counterparty"] == "4_D"][0]
    assert d["currency"] == "Euro" and d["total_amount"] == 300.0


def test_second_hop_activity():
    b = [r for r in get_neighbors("1_A", CASE_TIME)["accounts_paid"] if r["counterparty"] == "2_B"][0]
    assert b["cp_unique_receivers"] == 2 and b["cp_unique_senders"] == 1  # B pays A and E; only A pays B
