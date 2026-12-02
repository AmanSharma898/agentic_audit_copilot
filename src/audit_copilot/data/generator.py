"""Synthetic transaction data for a fictional mid-size company, with planted red flags.

Everything is seeded, so the same seed always gives the same dataset. The planted cases are
written to ``ground_truth`` and are what screening and, later, the agents are scored against.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from audit_copilot import config

DEPARTMENTS = ("Engineering", "Production", "Sales", "Finance", "IT", "Facilities")
VENDOR_CATEGORIES = {
    # category: median invoice amount in EUR
    "office_supplies": 250.0,
    "it_services": 1_800.0,
    "logistics": 900.0,
    "consulting": 3_500.0,
    "facility_services": 1_200.0,
    "raw_materials": 2_600.0,
}
NORMAL_COUNTRIES = ("DE", "AT", "NL", "FR", "PL", "IT", "CH", "GB", "US")
NORMAL_COUNTRY_WEIGHTS = (0.62, 0.08, 0.06, 0.05, 0.06, 0.04, 0.04, 0.03, 0.02)
EXPENSE_RANGES = {
    # category: (low, high) per claim, or per night for hotel. Kept below the caps.
    "meals": (12.0, 58.0),
    "hotel": (79.0, 175.0),
    "taxi": (11.0, 75.0),
    "train": (29.0, 189.0),  # no cap: rail is governed by class of travel, not amount
}


@dataclass
class Dataset:
    employees: pd.DataFrame
    vendors: pd.DataFrame
    transactions: pd.DataFrame
    ground_truth: pd.DataFrame


class _Builder:
    def __init__(self, seed: int, year: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.fake = Faker("de_DE")
        self.fake.seed_instance(seed)
        self.year = year
        self.rows: list[dict] = []
        self.truth: list[dict] = []
        self._key = itertools.count()
        self._invoice_seq = itertools.count(1)
        self._case_seq = itertools.count(1)

    # ---------- master data ----------

    def employees(self) -> pd.DataFrame:
        rows = [self._employee("E001", "cfo", "Finance", None)]
        n = 2
        for dept in DEPARTMENTS:
            head_id = f"E{n:03d}"
            n += 1
            rows.append(self._employee(head_id, "head", dept, "E001"))
            for _ in range(2):
                lead_id = f"E{n:03d}"
                n += 1
                rows.append(self._employee(lead_id, "team_lead", dept, head_id))
                for _ in range(3):
                    rows.append(self._employee(f"E{n:03d}", "staff", dept, lead_id))
                    n += 1
        return pd.DataFrame(rows)

    def _employee(self, emp_id: str, role: str, dept: str, manager: str | None) -> dict:
        limit = config.APPROVAL_LIMITS[role]
        return {
            "employee_id": emp_id,
            "name": self.fake.name(),
            "department": dept,
            "role": role,
            "manager_id": manager,
            "approval_limit_eur": None if np.isinf(limit) else limit,
        }

    def vendors(self, n_normal: int = 60) -> pd.DataFrame:
        rows = []
        cats = list(VENDOR_CATEGORIES)
        for i in range(1, n_normal + 1):
            country = self.rng.choice(NORMAL_COUNTRIES, p=NORMAL_COUNTRY_WEIGHTS)
            rows.append(self._vendor(f"V{i:03d}", str(country), cats[i % len(cats)]))
        # Two vendors in high-risk jurisdictions are in the master data and get ordinary,
        # non-round invoices, so the round-amount rule has to tell them apart.
        for j, country in enumerate(sorted(config.HIGH_RISK_COUNTRIES)[:2], start=1):
            rows.append(self._vendor(f"V{n_normal + j:03d}", country, "consulting"))
        return pd.DataFrame(rows)

    def _vendor(self, vendor_id: str, country: str, category: str) -> dict:
        return {
            "vendor_id": vendor_id,
            "name": self.fake.company(),
            "country": country,
            "category": category,
            "iban": self.fake.iban(),
            "onboarded_on": self.fake.date_between(
                datetime(self.year - 6, 1, 1), datetime(self.year - 1, 6, 30)
            ).isoformat(),
        }

    # ---------- time helpers ----------

    def _business_day(self) -> datetime:
        start = datetime(self.year, 1, 2)
        while True:
            d = start + timedelta(days=int(self.rng.integers(0, 360)))
            if d.weekday() < 5:
                return d

    def _office_time(self, day: datetime) -> datetime:
        return day.replace(
            hour=int(self.rng.integers(8, 17)), minute=int(self.rng.integers(0, 60))
        )

    def _approval_after(self, booked: datetime) -> datetime:
        d = booked + timedelta(days=int(self.rng.integers(0, 4)))
        while d.weekday() >= 5:
            d += timedelta(days=1)
        t = d.replace(hour=int(self.rng.integers(8, 18)), minute=int(self.rng.integers(0, 60)))
        return max(t, booked + timedelta(minutes=5))

    # ---------- approval chain ----------

    def _approver(self, emp: pd.DataFrame, requester: str, amount: float) -> str:
        """Walk up the line until a manager's limit covers the amount (PAY-2.1)."""
        by_id = emp.set_index("employee_id")
        current = by_id.loc[requester, "manager_id"]
        while current is not None:
            role = by_id.loc[current, "role"]
            if amount <= config.APPROVAL_LIMITS[role]:
                return current
            current = by_id.loc[current, "manager_id"]
        return "E001"

    # ---------- transactions ----------

    def _add(self, **row) -> int:
        key = next(self._key)
        base = {
            "_key": key,
            "vendor_id": None,
            "vendor_name": None,
            "vendor_country": None,
            "invoice_no": None,
            "expense_category": None,
            "nights": None,
        }
        base.update(row)
        self.rows.append(base)
        return key

    def _invoice_no(self, vendor_id: str) -> str:
        return f"INV-{vendor_id}-{self.year}-{next(self._invoice_seq):05d}"

    def _invoice_amount(self, category: str) -> float:
        median = VENDOR_CATEGORIES[category]
        amount = float(self.rng.lognormal(np.log(median), 0.75))
        if amount < 40.0:  # redraw small amounts instead of clipping them to one value,
            amount = float(self.rng.uniform(40.0, 100.0))  # which would fake duplicates
        amount = round(min(amount, 60_000.0), 2)
        if amount % config.ROUND_AMOUNT_UNIT == 0:  # keep round sums for planted cases only
            amount += 0.37
        return amount

    def normal_invoices(self, emp: pd.DataFrame, ven: pd.DataFrame, n: int) -> None:
        requesters = emp[emp.role.isin(["staff", "team_lead"])].employee_id.to_numpy()
        for _ in range(n):
            v = ven.iloc[int(self.rng.integers(0, len(ven)))]
            requester = str(self.rng.choice(requesters))
            amount = self._invoice_amount(v.category)
            booked = self._office_time(self._business_day())
            self._add(
                txn_type="invoice",
                booked_at=booked,
                amount_eur=amount,
                vendor_id=v.vendor_id,
                vendor_name=v["name"],
                vendor_country=v.country,
                invoice_no=self._invoice_no(v.vendor_id),
                requester_id=requester,
                approver_id=self._approver(emp, requester, amount),
                approved_at=self._approval_after(booked),
                description=f"{v.category.replace('_', ' ')} invoice",
            )

    def normal_expenses(self, emp: pd.DataFrame, n: int) -> None:
        claimants = emp[emp.role != "cfo"].employee_id.to_numpy()
        cats = list(EXPENSE_RANGES)
        for _ in range(n):
            requester = str(self.rng.choice(claimants))
            cat = cats[int(self.rng.integers(0, len(cats)))]
            low, high = EXPENSE_RANGES[cat]
            nights = int(self.rng.integers(1, 5)) if cat == "hotel" else None
            unit = round(float(self.rng.uniform(low, high)), 2)
            amount = round(unit * (nights or 1), 2)
            booked = self._office_time(self._business_day())
            self._add(
                txn_type="expense",
                booked_at=booked,
                amount_eur=amount,
                requester_id=requester,
                approver_id=self._approver(emp, requester, amount),
                approved_at=self._approval_after(booked),
                expense_category=cat,
                nights=nights,
                description=f"{cat} expense claim",
            )

    # ---------- planted red flags ----------

    def _truth(self, flag: str, keys: list[int], clause: str | None = None) -> None:
        case_id = f"C{next(self._case_seq):03d}"
        for i, key in enumerate(keys):
            self.truth.append(
                {
                    "case_id": case_id,
                    "red_flag": flag,
                    "clause": clause or config.CLAUSES[flag],
                    "_key": key,
                    "primary": i == len(keys) - 1 if flag == "duplicate_payment" else True,
                }
            )

    def plant_split_invoices(self, emp: pd.DataFrame, ven: pd.DataFrame, n: int) -> None:
        staff = emp[emp.role == "staff"].employee_id.to_numpy()
        normal = ven[~ven.country.isin(config.HIGH_RISK_COUNTRIES)]
        limit = config.TEAM_LEAD_LIMIT
        for _ in range(n):
            v = normal.iloc[int(self.rng.integers(0, len(normal)))]
            requester = str(self.rng.choice(staff))
            day = self._business_day()
            keys = []
            for k in range(int(self.rng.integers(2, 4))):
                amount = round(float(self.rng.uniform(0.92 * limit, limit - 10)), 2)
                booked = self._office_time(day + timedelta(days=2 * k))
                keys.append(
                    self._add(
                        txn_type="invoice",
                        booked_at=booked,
                        amount_eur=amount,
                        vendor_id=v.vendor_id,
                        vendor_name=v["name"],
                        vendor_country=v.country,
                        invoice_no=self._invoice_no(v.vendor_id),
                        requester_id=requester,
                        approver_id=self._approver(emp, requester, amount),
                        approved_at=self._approval_after(booked),
                        description=f"{v.category.replace('_', ' ')} invoice, part {k + 1}",
                    )
                )
            self._truth("split_invoice", keys)

    def plant_duplicate_payments(self, n: int) -> None:
        invoices = [r for r in self.rows if r["txn_type"] == "invoice"]
        picks = self.rng.choice(len(invoices), size=n, replace=False)
        for idx in picks:
            orig = invoices[int(idx)]
            booked = self._office_time(
                orig["booked_at"] + timedelta(days=int(self.rng.integers(3, 21)))
            )
            dup = {k: v for k, v in orig.items() if k != "_key"}
            dup.update(booked_at=booked, approved_at=self._approval_after(booked))
            self._truth("duplicate_payment", [orig["_key"], self._add(**dup)])

    def plant_unknown_vendors(self, emp: pd.DataFrame, n: int) -> None:
        requesters = emp[emp.role.isin(["staff", "team_lead"])].employee_id.to_numpy()
        for i in range(n):
            requester = str(self.rng.choice(requesters))
            amount = round(float(self.rng.uniform(1_200, 4_800)), 2)
            booked = self._office_time(self._business_day())
            vendor_id = f"V9{i + 1:02d}"
            self._add(
                txn_type="invoice",
                booked_at=booked,
                amount_eur=amount,
                vendor_id=vendor_id,
                vendor_name=self.fake.company(),
                vendor_country=str(self.rng.choice(["DE", "CY", "LU"])),
                invoice_no=self._invoice_no(vendor_id),
                requester_id=requester,
                approver_id=self._approver(emp, requester, amount),
                approved_at=self._approval_after(booked),
                description="consulting services",
            )
            self._truth("unknown_vendor", [self.rows[-1]["_key"]])

    def plant_self_approvals(self, emp: pd.DataFrame, ven: pd.DataFrame, n: int) -> None:
        approvers = emp[emp.role.isin(["team_lead", "head"])].employee_id.to_numpy()
        normal = ven[~ven.country.isin(config.HIGH_RISK_COUNTRIES)]
        for i in range(n):
            requester = str(self.rng.choice(approvers))
            v = normal.iloc[int(self.rng.integers(0, len(normal)))]
            amount = round(float(self.rng.uniform(800, 4_900)), 2)
            booked = self._office_time(self._business_day())
            if i % 2 == 0:  # weekend approval
                d = booked + timedelta(days=(5 - booked.weekday()) % 7 or 7)
                approved = d.replace(hour=int(self.rng.integers(10, 17)))
            else:  # late-night approval on a weekday
                approved = booked.replace(hour=int(self.rng.integers(21, 24)), minute=12)
            key = self._add(
                txn_type="invoice",
                booked_at=booked,
                amount_eur=amount,
                vendor_id=v.vendor_id,
                vendor_name=v["name"],
                vendor_country=v.country,
                invoice_no=self._invoice_no(v.vendor_id),
                requester_id=requester,
                approver_id=requester,
                approved_at=approved,
                description=f"{v.category.replace('_', ' ')} invoice",
            )
            self._truth("self_approval", [key])

    def plant_round_high_risk(self, emp: pd.DataFrame, ven: pd.DataFrame, n: int) -> None:
        risky = ven[ven.country.isin(config.HIGH_RISK_COUNTRIES)]
        requesters = emp[emp.role.isin(["staff", "team_lead"])].employee_id.to_numpy()
        for i in range(n):
            v = risky.iloc[i % len(risky)]
            requester = str(self.rng.choice(requesters))
            amount = float(self.rng.choice([7_000, 10_000, 15_000, 20_000]))
            booked = self._office_time(self._business_day())
            key = self._add(
                txn_type="invoice",
                booked_at=booked,
                amount_eur=amount,
                vendor_id=v.vendor_id,
                vendor_name=v["name"],
                vendor_country=v.country,
                invoice_no=self._invoice_no(v.vendor_id),
                requester_id=requester,
                approver_id=self._approver(emp, requester, amount),
                approved_at=self._approval_after(booked),
                description="advisory fee",
            )
            self._truth("round_amount_high_risk", [key])

    def plant_expense_over_cap(self, emp: pd.DataFrame, n: int) -> None:
        claimants = emp[emp.role.isin(["staff", "team_lead"])].employee_id.to_numpy()
        for i in range(n):
            requester = str(self.rng.choice(claimants))
            cat = "hotel" if i % 2 == 0 else "meals"
            if cat == "hotel":
                nights = int(self.rng.integers(1, 3))
                amount = round(float(self.rng.uniform(290, 450)) * nights, 2)
            else:
                nights = None
                amount = round(float(self.rng.uniform(140, 230)), 2)
            booked = self._office_time(self._business_day())
            key = self._add(
                txn_type="expense",
                booked_at=booked,
                amount_eur=amount,
                requester_id=requester,
                approver_id=self._approver(emp, requester, amount),
                approved_at=self._approval_after(booked),
                expense_category=cat,
                nights=nights,
                description=f"{cat} expense claim",
            )
            self._truth("expense_over_cap", [key], config.EXPENSE_CAP_CLAUSES[cat])

    # ---------- assemble ----------

    def finish(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        tx = pd.DataFrame(self.rows).sort_values(["booked_at", "_key"]).reset_index(drop=True)
        tx["txn_id"] = [f"T{i:05d}" for i in range(1, len(tx) + 1)]
        key_to_id = dict(zip(tx["_key"], tx["txn_id"], strict=True))
        truth = pd.DataFrame(self.truth)
        truth["txn_id"] = truth["_key"].map(key_to_id)
        truth = truth.drop(columns="_key")[["case_id", "red_flag", "clause", "txn_id", "primary"]]
        tx["nights"] = tx["nights"].astype("Int64")
        cols = [
            "txn_id", "txn_type", "booked_at", "amount_eur", "vendor_id", "vendor_name",
            "vendor_country", "invoice_no", "requester_id", "approver_id", "approved_at",
            "expense_category", "nights", "description",
        ]
        return tx[cols], truth.sort_values(["case_id", "txn_id"]).reset_index(drop=True)


def generate(
    seed: int = 42,
    *,
    n_invoices: int = 1_500,
    n_expenses: int = 900,
    cases_per_flag: int = 3,
    year: int = 2026,
) -> Dataset:
    """Build the full synthetic dataset. Same seed, same data."""
    b = _Builder(seed, year)
    emp = b.employees()
    ven = b.vendors()
    b.normal_invoices(emp, ven, n_invoices)
    b.normal_expenses(emp, n_expenses)
    b.plant_split_invoices(emp, ven, cases_per_flag)
    b.plant_duplicate_payments(cases_per_flag)
    b.plant_unknown_vendors(emp, cases_per_flag)
    b.plant_self_approvals(emp, ven, cases_per_flag)
    b.plant_round_high_risk(emp, ven, cases_per_flag)
    b.plant_expense_over_cap(emp, cases_per_flag)
    tx, truth = b.finish()
    return Dataset(employees=emp, vendors=ven, transactions=tx, ground_truth=truth)
