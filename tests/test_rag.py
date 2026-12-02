from pathlib import Path

import pytest

from audit_copilot import config
from audit_copilot.rag import chunk_folder

POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"


def test_one_chunk_per_clause_plus_annex():
    chunks = chunk_folder(POLICY_DIR)
    ids = [c.clause_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert "PAY-ANNEX-A" in ids
    cited = set(config.CLAUSES.values()) | set(config.EXPENSE_CAP_CLAUSES.values())
    assert cited <= set(ids)


def test_table_stays_with_its_clause(index):
    text = index.get("PAY-2.1").text
    assert "Team lead" in text and "EUR 5,000" in text
    assert "|---" not in text


def test_annex_lists_high_risk_countries(index):
    text = index.get("PAY-ANNEX-A").text
    for country in config.HIGH_RISK_COUNTRIES:
        assert f"- {country} " in text


# Queries written the way screening describes each red flag.
QUERIES = [
    ("PROC-4.2", "3 invoices from V012 requested by E020 within 10 days, each below the "
                 "EUR 5,000.00 approval limit, together EUR 14,250.10"),
    ("PAY-4.1", "V033 paid EUR 1,234.56 twice, 12 days apart (same invoice number INV-1)"),
    ("PROC-2.1", "payment of EUR 2,345.00 to V901 (Muster GmbH), which is not in the vendor "
                 "master data"),
    ("PAY-3.1", "segregation of duties: E010 requested a payment of EUR 3,000.10 (invoice) "
                "and approved it themselves, approved outside business hours (Sat 14:00)"),
    ("PAY-5.2", "round sum of EUR 10,000.00 to V061 in high-risk jurisdiction IR"),
    ("TE-3.2", "hotel claim of EUR 350.00 per night by E022, cap is EUR 180.00"),
    ("TE-3.1", "meals claim of EUR 180.00 per claim by E022, cap is EUR 60.00"),
    ("TE-3.3", "taxi claim of EUR 140.00 per ride by E022, cap is EUR 80.00"),
]


@pytest.mark.parametrize("expected,query", QUERIES)
def test_hybrid_search_ranks_governing_clause_first(index, expected, query):
    assert index.search(query, k=3)[0].chunk.clause_id == expected


def test_keyword_search_finds_clause_numbers(index):
    hits = index.search("PROC-3.1 quotes", k=3)
    assert hits[0].chunk.clause_id == "PROC-3.1"
