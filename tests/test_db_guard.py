"""The agent must never be able to read the answer key."""
import pytest

from case_agent.db import query


@pytest.mark.parametrize("sql", [
    "SELECT is_laundering FROM transactions",
    "SELECT * FROM transactions WHERE split = 'test'",
    "SELECT IS_LAUNDERING FROM transactions",
])
def test_label_columns_are_blocked(sql):
    with pytest.raises(PermissionError):
        query(sql)


def test_normal_queries_work():
    assert query("SELECT count(*) AS n FROM transactions")[0]["n"] == 8
