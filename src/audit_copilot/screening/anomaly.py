"""Unsupervised anomaly score (Isolation Forest) to catch cases no rule describes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = (
    "log_amount",
    "amount_vs_peer_median",
    "approval_hour",
    "approval_weekend",
    "approval_delay_hours",
    "log_vendor_frequency",
    "is_round_100",
    "is_invoice",
)


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    """One numeric row per transaction. Peers are the same vendor (invoices) or category."""
    peer = np.where(tx.txn_type == "invoice", tx.vendor_id.astype(str), tx.expense_category)
    peer = pd.Series(peer, index=tx.index)
    peer_median = tx.groupby(peer)["amount_eur"].transform("median")
    vendor_freq = tx.groupby(tx.vendor_id.fillna("_expense"))["txn_id"].transform("count")
    delay = (tx.approved_at - tx.booked_at).dt.total_seconds() / 3600
    return pd.DataFrame(
        {
            "log_amount": np.log1p(tx.amount_eur),
            "amount_vs_peer_median": np.log((tx.amount_eur + 1) / (peer_median + 1)),
            "approval_hour": tx.approved_at.dt.hour,
            "approval_weekend": (tx.approved_at.dt.day_of_week >= 5).astype(int),
            "approval_delay_hours": delay.clip(lower=0),
            "log_vendor_frequency": np.log1p(vendor_freq),
            "is_round_100": (tx.amount_eur % 100 == 0).astype(int),
            "is_invoice": (tx.txn_type == "invoice").astype(int),
        },
        index=tx.index,
    )[list(FEATURES)]


def fit_anomaly_model(
    tx: pd.DataFrame, *, contamination: float = 0.01, seed: int = 0
) -> tuple[IsolationForest, pd.DataFrame]:
    """Fit the Isolation Forest; returns the model and its feature matrix."""
    X = build_features(tx)
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    model.fit(X)
    return model, X


def score_frame(tx: pd.DataFrame, model: IsolationForest, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "txn_id": tx.txn_id.to_numpy(),
            "anomaly_score": -model.score_samples(X),
            "is_anomaly": model.predict(X) == -1,
        }
    )


def anomaly_scores(
    tx: pd.DataFrame, *, contamination: float = 0.01, seed: int = 0
) -> pd.DataFrame:
    """Return ``txn_id``, ``anomaly_score`` (higher = stranger) and ``is_anomaly``."""
    model, X = fit_anomaly_model(tx, contamination=contamination, seed=seed)
    return score_frame(tx, model, X)
