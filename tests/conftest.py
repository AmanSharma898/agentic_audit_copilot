from pathlib import Path

import pytest

from audit_copilot.data import generate

POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"


@pytest.fixture(scope="session")
def dataset():
    return generate(seed=7, n_invoices=600, n_expenses=400)


@pytest.fixture(scope="session")
def index():
    from audit_copilot.rag import PolicyIndex

    return PolicyIndex.from_folder(POLICY_DIR)


@pytest.fixture(scope="session")
def store(dataset):
    from audit_copilot.tools.sql import TransactionStore

    return TransactionStore.from_dataset(dataset)


@pytest.fixture(scope="session")
def cases(dataset):
    from audit_copilot.agents.cases import build_cases
    from audit_copilot.screening import screen

    return build_cases(screen(dataset.transactions, dataset.vendors))
