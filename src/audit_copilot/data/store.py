"""Load the dataset into SQLite and read it back. The agents query this store in milestone 2."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from audit_copilot.data.generator import Dataset

TABLES = ("employees", "vendors", "transactions", "ground_truth")
_DATETIME_COLS = {"transactions": ["booked_at", "approved_at"]}


def write_tables(ds: Dataset, con: sqlite3.Connection) -> None:
    for name in TABLES:
        df = getattr(ds, name).copy()
        for col in _DATETIME_COLS.get(name, []):
            df[col] = df[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
        df.to_sql(name, con, index=False)
    con.execute("CREATE INDEX idx_tx_vendor ON transactions(vendor_id)")
    con.execute("CREATE INDEX idx_tx_requester ON transactions(requester_id)")
    con.commit()


def save_sqlite(ds: Dataset, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        write_tables(ds, con)
    finally:
        con.close()
    return path


def load_sqlite(path: str | Path) -> Dataset:
    with sqlite3.connect(Path(path)) as con:
        frames = {
            name: pd.read_sql(
                f"SELECT * FROM {name}", con, parse_dates=_DATETIME_COLS.get(name)
            )
            for name in TABLES
        }
    tx = frames["transactions"]
    tx["nights"] = tx["nights"].astype("Int64")
    frames["ground_truth"]["primary"] = frames["ground_truth"]["primary"].astype(bool)
    return Dataset(**frames)


def save_csv(ds: Dataset, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        getattr(ds, name).to_csv(folder / f"{name}.csv", index=False)
