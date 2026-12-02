"""Altair charts for the Streamlit UI.

Colour follows the job: one series is one hue (blue); risk and status colours are reserved
for risk and always shown next to a text label; grid and axes are hairlines. Every chart has
a tooltip.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

BLUE = "#257de0"
GRAY = "#c2c2c2"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
RISK_COLOURS = {"high": "#dc3c3d", "medium": "#f18a59", "low": "#fbb315"}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure(font=FONT, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=INK_2, titleColor=INK_2, gridColor=GRID, domainColor=GRAY,
            tickColor=GRAY, labelFontSize=12, titleFontSize=12, titleFontWeight="normal",
        )
    )


def ranked_bars(df: pd.DataFrame, label: str, value: str, *, value_title: str,
                fmt: str = ",.0f", colour: str = BLUE) -> alt.Chart:
    """Horizontal bars, largest first, one hue."""
    height = max(120, 34 * len(df))
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{value}:Q", title=value_title, axis=alt.Axis(format=fmt, tickMinStep=1)),
        tooltip=[alt.Tooltip(f"{label}:N", title=label.replace("_", " ").capitalize()),
                 alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)],
    )
    bars = base.mark_bar(color=colour, cornerRadiusEnd=4, height=18)
    text = base.mark_text(align="left", dx=4, color=INK_2, fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=fmt))
    return _style(bars + text, height)


def risk_bars(counts: dict[str, int]) -> alt.Chart:
    """Findings per risk level: reserved risk colours, each bar labelled by name."""
    df = pd.DataFrame(
        [{"risk": r, "findings": counts.get(r, 0), "order": i}
         for i, r in enumerate(("high", "medium", "low"))]
    )
    base = alt.Chart(df).encode(
        y=alt.Y("risk:N", sort=["high", "medium", "low"], title=None,
                axis=alt.Axis(labelExpr="upper(datum.label) + ' risk'")),
        x=alt.X("findings:Q", title="Findings", axis=alt.Axis(tickMinStep=1, format="d")),
        tooltip=[alt.Tooltip("risk:N", title="Risk"), alt.Tooltip("findings:Q", title="Findings")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("risk:N", scale=alt.Scale(domain=list(RISK_COLOURS),
                                                  range=list(RISK_COLOURS.values())),
                        legend=None))
    text = base.mark_text(align="left", dx=4, color=INK_2, fontSize=12).encode(
        text="findings:Q")
    return _style(bars + text, 130)


def monthly_columns(df: pd.DataFrame, value: str, *, value_title: str,
                    highlight: str | None = None) -> alt.Chart:
    """Columns per month in one hue; months in ``highlight`` column are emphasised."""
    enc = {
        "x": alt.X("yearmonth(month):O", title=None,
                   axis=alt.Axis(format="%b", labelAngle=0, ticks=False)),
        "y": alt.Y(f"{value}:Q", title=value_title, axis=alt.Axis(format="~s")),
        "tooltip": [alt.Tooltip("month:T", title="Month", format="%B %Y"),
                    alt.Tooltip(f"{value}:Q", title=value_title, format=",.0f")],
    }
    if highlight:
        enc["color"] = alt.condition(f"datum.{highlight} > 0", alt.value(BLUE), alt.value(GRAY))
        enc["tooltip"].append(alt.Tooltip(f"{highlight}:Q", title="Findings this month"))
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4, width={"band": 0.7}, color=BLUE).encode(
        **enc)  # a colour encoding, when present, overrides the mark colour
    return _style(chart, 220)
