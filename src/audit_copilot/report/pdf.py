"""PDF audit report (fpdf2, pure Python: no system libraries needed in Docker or CI)."""

from __future__ import annotations

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from audit_copilot.report.builder import ReportData, ReportItem

INK = (33, 37, 41)
MUTED = (108, 117, 125)
RULE = (206, 212, 218)
RISK_COLOURS = {"high": (176, 42, 55), "medium": (191, 110, 0), "low": (73, 80, 87)}
_REPLACE = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"',
            "”": '"', "…": "...", " ": " ", "€": "EUR"}


def t(text: object) -> str:
    """Core PDF fonts are Latin-1; replace what they cannot show."""
    s = str(text)
    for a, b in _REPLACE.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


class _PDF(FPDF):
    def __init__(self, data: ReportData) -> None:
        super().__init__(format="A4")
        self.data = data
        self.set_margins(18, 18, 18)
        self.set_auto_page_break(True, margin=18)
        self.set_title(t(f"Audit report {data.run_id}"))
        self.set_author("Agentic Audit Copilot")

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        label = f"Audit report {self.data.run_id}"
        if self.data.draft:
            label += "  -  DRAFT"
        self.cell(0, 5, t(label), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, t(f"{self.data.company} (synthetic data)  |  page {self.page_no()}"),
                  align="C")

    # helpers
    def h1(self, text: str) -> None:
        self.set_font("Helvetica", "B", 18)
        self.set_text_color(*INK)
        self.multi_cell(0, 8, t(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def h2(self, text: str) -> None:
        if self.get_y() > self.h - 50:
            self.add_page()
        self.ln(4)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(*INK)
        self.cell(0, 7, t(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*RULE)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)

    def h3(self, text: str) -> None:
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*INK)
        self.multi_cell(0, 6, t(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def para(self, text: str, size: float = 10, style: str = "", colour=INK) -> None:
        self.set_font("Helvetica", style, size)
        self.set_text_color(*colour)
        self.multi_cell(0, 5, t(text), align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def label(self, text: str) -> None:
        self.ln(1)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*MUTED)
        self.cell(0, 5, t(text.upper()), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def table(self, rows: list[list[str]], widths: tuple[int, ...], align: str = "LEFT",
              size: float = 8.5) -> None:
        self.set_font("Helvetica", "", size)
        self.set_text_color(*INK)
        self.set_draw_color(*RULE)
        with super().table(col_widths=widths, text_align=align, line_height=4.6,
                           first_row_as_headings=True, borders_layout="HORIZONTAL_LINES",
                           headings_style=_heading_style()) as tbl:
            for r in rows:
                row = tbl.row()
                for cell in r:
                    row.cell(t(cell))
        self.ln(2)


def _heading_style():
    from fpdf.fonts import FontFace

    return FontFace(emphasis="BOLD", color=MUTED, fill_color=(248, 249, 250))


def _finding(pdf: _PDF, n: int, f: ReportItem) -> None:
    if pdf.get_y() > pdf.h - 70:
        pdf.add_page()
    pdf.ln(3)
    pdf.h3(f"{n}. {f.title} ({f.case_id})")
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*RISK_COLOURS.get(f.risk_level, MUTED))
    pdf.cell(28, 5, t(f"{f.risk_level.upper()} RISK"))
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*MUTED)
    conf = f"{(f.confidence or 0):.0%}"
    pdf.cell(0, 5, t(f"{f.red_flag_label}  |  confidence {conf}  |  {f.status_label}"),
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)
    pdf.para(f.rationale)
    if f.clauses:
        pdf.label("Policy basis")
        for c in f.clauses:
            pdf.para(f"{c.clause_id} ({c.policy}): {c.text.replace(chr(10), ' ')}", size=9)
    pdf.label("Transactions")
    rows = [["ID", "Date", "Amount (EUR)", "Counterparty", "Req.", "Appr.", "Approved at"]]
    rows += [[x.txn_id, x.date, f"{x.amount_eur:,.2f}", x.counterparty, x.requester, x.approver,
              x.approved_at] for x in f.transactions]
    pdf.table(rows, (15, 18, 20, 50, 11, 11, 25))
    if f.review:
        r = f.review
        note = f'Review: {r["decision"]} by {r["reviewer"]} on {r.get("reviewed_at") or ""}'
        if r.get("comment"):
            note += f' - "{r["comment"]}"'
        pdf.para(note, size=9, style="I", colour=MUTED)


def render_pdf(data: ReportData) -> bytes:
    pdf = _PDF(data)
    pdf.add_page()
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 6, "AUDIT REPORT", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.h1(data.company)
    if data.draft:
        pdf.para(f"DRAFT - {len(data.pending)} case(s) still await review; not final.",
                 style="B", colour=RISK_COLOURS["high"])
    pdf.ln(2)
    s = data.summary
    pdf.table(
        [["", ""],
         ["Audit run", data.run_id],
         ["Period audited", f"{data.period[0]} to {data.period[1]}"],
         ["Generated", data.generated_at],
         ["Model", data.model],
         ["Transactions screened", str(data.screening.get("transactions", "n/a"))],
         ["Cases investigated", str(s["cases"])]],
        (45, 129), size=9.5,
    )

    pdf.h2("1. Summary")
    pdf.para(
        f"{s['findings']} finding(s): {s['by_risk']['high']} high, {s['by_risk']['medium']} "
        f"medium and {s['by_risk']['low']} low risk. Transactions involved in findings total "
        f"EUR {s['amount_at_issue_eur']:,.2f}."
    )
    pdf.ln(1)
    if s["by_red_flag"]:
        pdf.table([["Red flag", "Findings"]] + [[k, str(v)] for k, v in s["by_red_flag"].items()],
                  (90, 25), size=9)
    rv = s["reviewed"]
    pdf.para(
        f"Human oversight: {rv['approved']} approved, {rv['edited']} edited and "
        f"{rv['rejected']} rejected by a reviewer; {rv['auto_accepted']} accepted without "
        f"review; {rv['awaiting_review']} awaiting review.", size=9.5,
    )

    pdf.h2("2. Findings")
    if not data.findings:
        pdf.para("No findings.")
    for n, f in enumerate(data.findings, start=1):
        _finding(pdf, n, f)

    if data.pending:
        pdf.h2("Awaiting review")
        pdf.table([["Case", "Red flag", "Risk", "Why it needs review"]] +
                  [[f.case_id, f.red_flag_label, f.risk_level, "; ".join(f.review_reasons)]
                   for f in data.pending], (22, 40, 16, 96))

    pdf.h2("3. Cases cleared")
    pdf.para("Cases screening flagged where the investigation found no policy breach.", size=9,
             colour=MUTED)
    if data.cleared:
        pdf.table([["Case", "Transactions", "Reason", "Status"]] +
                  [[f.case_id, ", ".join(x.txn_id for x in f.transactions), f.rationale,
                    f.status_label] for f in data.cleared], (20, 22, 100, 32))
    else:
        pdf.para("None.")

    pdf.h2("4. Findings rejected by a reviewer")
    if data.rejected:
        pdf.table([["Case", "Proposed finding", "Reviewer", "Comment"]] +
                  [[f.case_id, f.title, f.review["reviewer"], f.review.get("comment") or "-"]
                   for f in data.rejected if f.review], (20, 60, 30, 64))
    else:
        pdf.para("None.")

    if data.failed:
        pdf.h2("Cases where the investigation failed")
        for f in data.failed:
            pdf.para(f"{f.case_id}: {f.rationale}", size=9)

    pdf.h2("5. Method and controls")
    integrity = ("passed" if data.integrity.get("ok")
                 else f"FAILED at entry {data.integrity.get('broken_at')}")
    for line in (
        "Screening: six deterministic rules, each tied to a policy clause, plus an anomaly "
        "model (Isolation Forest). Only flagged transactions are investigated.",
        "Investigation: LangGraph multi-agent system. A supervisor routes each case to an "
        "investigator (database tools), a policy agent (hybrid search over the internal "
        "policies) and an assessor that writes the finding.",
        "Guardrails: personal data is masked and suspected prompt injections are removed before "
        "any model call; a finding is accepted only if every cited clause and transaction exists.",
        "Human oversight: high-risk, low-confidence, guardrail-rejected and possibly manipulated "
        "cases pause until an auditor approves, edits or rejects them.",
        f"Record keeping: every model call, tool call, verdict and review decision is in a "
        f"hash-chained decision log ({data.integrity.get('entries', 0)} entries; integrity "
        f"check {integrity}).",
        "The EU AI Act does not list fraud detection as high-risk (Annex III); these controls "
        "apply its high-risk requirements (Art. 12 to 15) voluntarily.",
    ):
        pdf.para(f"- {line}", size=9.5)
        pdf.ln(1)
    pdf.ln(2)
    pdf.para("All company data in this report is synthetic.", size=8.5, style="I", colour=MUTED)
    return bytes(pdf.output())
