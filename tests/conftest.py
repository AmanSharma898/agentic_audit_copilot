import pytest

from audit_copilot.data import generate


@pytest.fixture(scope="session")
def dataset():
    return generate(seed=7, n_invoices=600, n_expenses=400)
