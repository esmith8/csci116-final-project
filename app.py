#############################################################
# This script was prompt engineered using Gemini Hydrogen 4.0
# All writing here is my own, although some of it was refined
# using Gemini Hydrogen 4.0 
#############################################################
from dataclasses import dataclass, field
from pathlib import Path
import textwrap
from nicegui import ui
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from db import HousingRepository
import os

APP_ICON_PATH = Path(__file__).resolve().parent / "public_domain_vector.svg"


VARIABLE_OPTIONS: dict[str, str] = {
    "condo_co_op_home_price": "Condo / Co-op Home Price",
    "single_family_home_price": "Single-Family Home Price",
    "single_family_rental_price": "Single-Family Monthly Rent",
    "multifamily_rental_price": "Multi-Family Monthly Rent",
}

VARIABLE_COLORS: dict[str, str] = {
    "condo_co_op_home_price": "#2563eb",
    "single_family_home_price": "#0f766e",
    "single_family_rental_price": "#d97706",
    "multifamily_rental_price": "#7c3aed",
}

AFFORDABILITY_INCOME_OPTIONS: dict[str, str] = {
    "after_tax": "Minimum After-Tax Income",
    "pre_tax": "Estimated Minimum Pre-Tax Income",
}

HOME_DEPENDENT_VARIABLES: set[str] = {
    "condo_co_op_home_price",
    "single_family_home_price",
}

PREDICTOR_USAGE_MODES: dict[str, str] = {
    "all": "All Predictors",
    "consolidated": "Consolidated Predictors",
}

SPIDER_PALETTE: list[tuple[str, str]] = [
    ("#1d4ed8", "rgba(29, 78, 216, 0.22)"),   # Primary Metro
    ("#0f766e", "rgba(15, 118, 110, 0.22)"),  # Comparison Metro 1
    ("#d97706", "rgba(217, 119, 6, 0.22)"),   # Comparison Metro 2
    ("#7c3aed", "rgba(124, 58, 237, 0.22)"),  # Comparison Metro 3
]

COMPARE_VIEW_MODES: dict[str, str] = {
    "quality_of_life": "Quality of Life Comparison",
    "historical": "Historical Comparison",
}

FILING_STATUS_OPTIONS: dict[str, str] = {
    "single": "Single",
    "married_joint": "Married Filing Jointly",
}

DEFAULT_COMPARE_REGION_IDS: list[int] = [394404, 394711, 753899]
DEFAULT_HISTORICAL_QUARTERS = 8  # 2 years (8 quarters) before the forecast

FRED_GROUP_HEADERS: list[str] = sorted(
    [
        "Consumer Price Index",
        "Home Vacancy Rate",
        "Homeowner Vacancy Rate",
        "Homeownership Rate",
        "New Private Housing Structures",
        "New Private Housing Units Authorized",
        "Rental Vacancy Rate",
        "Resident Population",
    ],
    key=str.lower,
)

AI_USAGE_TEXT: str = (
    "Gemini Hydrogen 4.0 was used for the purpose of debugging and writing scripts. "
    "Each code file contains comments noting where Gemini Hydrogen 4.0 was used and "
    "if it was used to generate the script in it's entirety. I utilized a significant "
    "amount of iteration with Gemini Hydrogen 4.0 to create the db.py and app.py files, "
    "where I did very little coding by hand (primarily for time reasons and because I "
    "haven't used NiceGUI before). Looking back, I'm really surprised that prompt "
    "engineering in general has become so effective that I can use a widely available "
    "AI/LLM Model to develop a very usable dashboard in a matter of days. All of the "
    "inputs and outputs have been tested and reviewed by hand, especially the income "
    "estimate calculations and metric derivations, as I will never trust the output of "
    "AI at face value. Gemini Hydrogen 4.0 was also used to review my writing and provide some wording changes "
    "to improve the clarity and conciseness of what I was attempting to convey. I also found out about the Neural "
    "Network Autoregressive model by using Gemini Hydrogen 4.0 to search for suitable neural network models for "
    "forecasting purposes. I'm very happy with that particular model as it was already included in the forecast R library which I was "
    "already using and familiar with."
)


@dataclass
class AppState:
    region_id: int = 394312  # Default: Albuquerque, NM
    dependent_variable: str = "single_family_home_price"
    compare_region_ids: list[int] = field(
        default_factory=lambda: list(DEFAULT_COMPARE_REGION_IDS)
    )
    selected_forecast_quarter: str = ""
    compare_view_mode: str = "quality_of_life"
    compare_radial_direction: str = "outer_best"  # "outer_best" or "center_best"
    compare_scale_mode: str = "percentile"          # "absolute" or "percentile"
    compare_history_metric: str = "price"
    compare_history_expanded: bool = False
    predictor_usage_mode: str = "consolidated"
    affordability_income_type: str = "pre_tax"
    affordability_table_expanded: dict[str, bool] = field(
        default_factory=lambda: {k: True for k in VARIABLE_OPTIONS}
    )
    historical_quarters: int = DEFAULT_HISTORICAL_QUARTERS
    retirement_contribution_pct: float = 15.0
    debt_repayment_amt: float = 2000.0
    everything_else_pct: float = 25.0
    filing_status: str = "single"
    condo_hoa_fee_amt: float = 500.0
    single_family_hoa_fee_amt: float = 0.0
    pending_scroll_target: str | None = None


class ExpansionGroupController:
    """Tracks a group of ui.expansion widgets and syncs an Expand All / Collapse All button."""

    def __init__(self, state_map: dict[str, bool] | None = None) -> None:
        self.expansions: list[ui.expansion] = []
        self.keys: list[str | None] = []
        self.state_map = state_map
        self.button: ui.button | None = None
        self._syncing: bool = False

    def _all_expanded(self) -> bool:
        return bool(self.expansions) and all(bool(exp.value) for exp in self.expansions)

    def sync(self) -> None:
        if self.button is None or self._syncing:
            return
        if self._all_expanded():
            self.button.set_text("Collapse All")
            self.button.props("icon=unfold_less")
        else:
            self.button.set_text("Expand All")
            self.button.props("icon=unfold_more")

    def toggle_all(self) -> None:
        target = not self._all_expanded()
        self._syncing = True
        try:
            for exp, key in zip(self.expansions, self.keys):
                exp.value = target
                if self.state_map is not None and key is not None:
                    self.state_map[key] = target
        finally:
            self._syncing = False
        self.sync()

    def make_button(self) -> ui.button:
        self.button = (
            ui.button("Expand All", on_click=self.toggle_all)
            .props("no-caps outline color=primary dense")
            .classes("px-3 py-1 bg-white")
        )
        self.sync()
        return self.button

    def add(
        self,
        title: str,
        value: bool = True,
        *,
        key: str | None = None,
        caption: str | None = None,
        header_classes: str = "text-xl font-bold text-slate-800 px-4 py-3",
    ) -> ui.expansion:
        def _on_change(e) -> None:
            if self.state_map is not None and key is not None:
                self.state_map[key] = bool(e.value)
            self.sync()

        exp = (
            ui.expansion(
                title,
                caption=caption,
                value=value,
                on_value_change=_on_change,
            )
            .props(f'header-class="{header_classes}"')
            .classes("w-full")
        )
        self.expansions.append(exp)
        self.keys.append(key)
        self.sync()
        return exp


repo = HousingRepository("config_template.toml")
metros_df = repo.get_metro_mappings()

CITY_OPTIONS: dict[int, str] = dict(
    zip(metros_df["region_id"], metros_df["label"])
)
METRO_LOOKUP: dict[int, dict] = (
    metros_df.set_index("region_id").to_dict(orient="index")
)

FORECAST_QUARTERS: list[str] = repo.get_forecast_quarters()[:4]
COMPARE_DATASET: dict = repo.get_metro_comparison_dataset()

albuquerque_match = metros_df.loc[
    (metros_df["city"] == "Albuquerque") & (metros_df["state"] == "NM"),
    "region_id",
]
default_region_id = int(albuquerque_match.iloc[0]) if not albuquerque_match.empty else 394312
valid_compare_defaults = [
    rid if rid in CITY_OPTIONS else default_region_id
    for rid in DEFAULT_COMPARE_REGION_IDS
]
state = AppState(
    region_id=default_region_id,
    compare_region_ids=valid_compare_defaults,
    selected_forecast_quarter=FORECAST_QUARTERS[0] if FORECAST_QUARTERS else "",
)


def clamp_historical_quarters() -> int:
    """Ensure state.historical_quarters never exceeds available non-NA observations."""
    max_quarters = repo.get_available_historical_count(
        state.region_id,
        state.dependent_variable,
    )
    state.historical_quarters = max(0, min(int(state.historical_quarters), max_quarters))
    return max_quarters

def format_value_with_standing(
    base_fmt: str,
    val: float | None,
    stats: dict | None,
    scale_mode: str,
) -> str:
    """Append (#rank/total) in Absolute mode or (XX.X%ile) in Percentile mode."""
    if val is None or stats is None:
        return base_fmt
    if scale_mode == "percentile":
        return f"{base_fmt} ({stats['percentile']:.1f}%ile)"
    return f"{base_fmt} (#{stats['rank']}/{stats['total']})"


def build_metro_spider_figure(
    region_id: int,
    dependent_variable: str,
    forecast_quarter: str,
    line_color: str,
    fill_color: str,
    scale_mode: str = "absolute",
    radial_direction: str = "outer_best",
) -> tuple[go.Figure, dict]:
    """Build a 5-spoke spider plot with selectable scale (Min-Max vs. Percentile) and radial direction."""
    var_label = VARIABLE_OPTIONS.get(dependent_variable, dependent_variable)
    forecasts = COMPARE_DATASET.get("forecasts", {})
    forecast_ranges = COMPARE_DATASET.get("forecast_ranges", {})
    forecast_stats_all = COMPARE_DATASET.get("forecast_stats", {})
    static_ranges = COMPARE_DATASET.get("static_ranges", {})
    static_stats_all = COMPARE_DATASET.get("static_stats", {})
    metro_entry = COMPARE_DATASET.get("metros", {}).get(region_id, {})

    price_val = forecasts.get((region_id, dependent_variable, forecast_quarter))
    price_min, price_max = forecast_ranges.get(
        (dependent_variable, forecast_quarter), (None, None)
    )
    price_stats = forecast_stats_all.get(
        (dependent_variable, forecast_quarter), {}
    ).get(region_id)

    crime_latest = metro_entry.get("crime_latest")
    crime_year = crime_latest[0] if crime_latest else None
    crime_val = crime_latest[1] if crime_latest else None
    crime_min, crime_max = static_ranges.get("crime_per_100k", (None, None))
    crime_stats = static_stats_all.get("crime_per_100k", {}).get(region_id)

    rpp_latest = metro_entry.get("rpp_latest")
    rpp_year = rpp_latest[0] if rpp_latest else None
    rpp_val = rpp_latest[1] if rpp_latest else None
    rpp_min, rpp_max = static_ranges.get("rpp_all_items", (None, None))
    rpp_stats = static_stats_all.get("rpp_all_items", {}).get(region_id)

    delay_latest = metro_entry.get("delay_latest")
    delay_year = delay_latest[0] if delay_latest else None
    delay_val = delay_latest[1] if delay_latest else None
    delay_min, delay_max = static_ranges.get("delay_hours", (None, None))
    delay_stats = static_stats_all.get("delay_hours", {}).get(region_id)

    unemp_latest = metro_entry.get("unemp_latest")
    unemp_quarter = unemp_latest[0] if unemp_latest else None
    unemp_val = unemp_latest[1] if unemp_latest else None
    unemp_min, unemp_max = static_ranges.get("unemployment_pct", (None, None))
    unemp_stats = static_stats_all.get("unemployment_pct", {}).get(region_id)

    missing_variables: list[str] = []
    if price_val is None:
        missing_variables.append(f"Forecasted {var_label} (Insufficient Data)")
    if crime_val is None:
        missing_variables.append("Total Crime per 100k (NA)")
    if rpp_val is None:
        missing_variables.append("Regional Price Parity: All Items (NA)")
    if delay_val is None:
        missing_variables.append("Annual Delay Hours / Auto Commuter (NA)")
    if unemp_val is None:
        missing_variables.append("Unemployment Rate Average (NA)")

    price_abs_r = normalize_to_all_metro_range(price_val, price_min, price_max)
    crime_abs_r = normalize_to_all_metro_range(crime_val, crime_min, crime_max)
    rpp_abs_r = normalize_to_all_metro_range(rpp_val, rpp_min, rpp_max)
    delay_abs_r = normalize_to_all_metro_range(delay_val, delay_min, delay_max)
    unemp_abs_r = normalize_to_all_metro_range(unemp_val, unemp_min, unemp_max)

    is_percentile = scale_mode == "percentile"
    if is_percentile:
        price_r = float(price_stats["percentile"]) if price_stats is not None else 0.0
        crime_r = float(crime_stats["percentile"]) if crime_stats is not None else 0.0
        rpp_r = float(rpp_stats["percentile"]) if rpp_stats is not None else 0.0
        delay_r = float(delay_stats["percentile"]) if delay_stats is not None else 0.0
        unemp_r = float(unemp_stats["percentile"]) if unemp_stats is not None else 0.0
    else:
        price_r = price_abs_r
        crime_r = crime_abs_r
        rpp_r = rpp_abs_r
        delay_r = delay_abs_r
        unemp_r = unemp_abs_r

    is_rental = "rental" in dependent_variable
    price_fmt = (
        f"${price_val:,.2f}{'/mo' if is_rental else ''}"
        if price_val is not None
        else "N/A (Insufficient Data)"
    )
    price_range_fmt = (
        f"${price_min:,.0f} – ${price_max:,.0f}"
        if price_min is not None and price_max is not None
        else "N/A"
    )

    crime_fmt = f"{crime_val:,.1f} / 100k" if crime_val is not None else "N/A"
    crime_range_fmt = (
        f"{crime_min:,.1f} – {crime_max:,.1f} / 100k"
        if crime_min is not None and crime_max is not None
        else "N/A"
    )

    rpp_fmt = f"{rpp_val:.2f}%" if rpp_val is not None else "N/A"
    rpp_range_fmt = (
        f"{rpp_min:.2f}% – {rpp_max:.2f}%"
        if rpp_min is not None and rpp_max is not None
        else "N/A"
    )

    delay_fmt = f"{delay_val:.1f} hrs" if delay_val is not None else "N/A"
    delay_range_fmt = (
        f"{delay_min:.1f} – {delay_max:.1f} hrs"
        if delay_min is not None and delay_max is not None
        else "N/A"
    )

    unemp_fmt = f"{unemp_val:.2f}%" if unemp_val is not None else "N/A"
    unemp_range_fmt = (
        f"{unemp_min:.2f}% – {unemp_max:.2f}%"
        if unemp_min is not None and unemp_max is not None
        else "N/A"
    )

    def _standing_lines(abs_pos: float, stats: dict | None, range_str: str) -> str:
        if stats is None:
            return f"All-Metro Range: {range_str}"
        rank_str = f"#{stats['rank']}/{stats['total']}"
        pct_str = f"{stats['percentile']:.1f}%ile"
        if is_percentile:
            return (
                f"Percentile (Lower = Better): {pct_str} (Rank {rank_str})<br>"
                f"Min-Max Position: {abs_pos:.1f}% ({range_str})"
            )
        return (
            f"Min-Max Position: {abs_pos:.1f}% (Rank {rank_str}, {pct_str})<br>"
            f"All-Metro Range: {range_str}"
        )

    spoke_labels = [
        f"Forecasted<br>{var_label}",
        "Total Crime<br>per 100k",
        "Regional Price<br>Parity (All Items)",
        "Annual Delay<br>Hours per Commuter",
        "Unemployment<br>Rate (%)",
    ]
    r_values = [price_r, crime_r, rpp_r, delay_r, unemp_r]
    hover_texts = [
        (
            f"<b>Forecasted {var_label} ({forecast_quarter or 'N/A'})</b><br>"
            f"Value: {price_fmt}<br>"
            f"{_standing_lines(price_abs_r, price_stats, price_range_fmt)}"
        ),
        (
            f"<b>Total Crime per 100,000 ({crime_year or 'N/A'})</b><br>"
            f"Value: {crime_fmt}<br>"
            f"{_standing_lines(crime_abs_r, crime_stats, crime_range_fmt)}"
        ),
        (
            f"<b>Regional Price Parities: All Items ({rpp_year or 'N/A'})</b><br>"
            f"Value: {rpp_fmt}<br>"
            f"{_standing_lines(rpp_abs_r, rpp_stats, rpp_range_fmt)}"
        ),
        (
            f"<b>Annual Delay Hours / Auto Commuter ({delay_year or 'N/A'} Q1)</b><br>"
            f"Value: {delay_fmt}<br>"
            f"{_standing_lines(delay_abs_r, delay_stats, delay_range_fmt)}"
        ),
        (
            f"<b>Unemployment Rate Average ({unemp_quarter or 'N/A'})</b><br>"
            f"Value: {unemp_fmt}<br>"
            f"{_standing_lines(unemp_abs_r, unemp_stats, unemp_range_fmt)}"
        ),
    ]

    theta_closed = spoke_labels + [spoke_labels[0]]
    r_closed = r_values + [r_values[0]]
    hover_closed = hover_texts + [hover_texts[0]]

    is_outer_best = radial_direction != "center_best"
    radial_range = [100, 0] if is_outer_best else [0, 100]
    radial_tickvals = [100, 75, 50, 25, 0] if is_outer_best else [0, 25, 50, 75, 100]
    if is_percentile:
        radial_ticktext = (
            ["Worst", "75th", "50th", "25th", "Best"]
            if is_outer_best
            else ["Best", "25th", "50th", "75th", "Worst"]
        )
    else:
        radial_ticktext = (
            ["Worst", "75%", "50%", "25%", "Best"]
            if is_outer_best
            else ["Best", "25%", "50%", "75%", "Worst"]
        )

    fig = go.Figure(
        go.Scatterpolar(
            r=r_closed,
            theta=theta_closed,
            fill="toself",
            fillcolor=fill_color,
            line=dict(color=line_color, width=2.5),
            marker=dict(size=7, color=line_color, line=dict(width=1, color="white")),
            hovertext=hover_closed,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=radial_range,
                tickvals=radial_tickvals,
                ticktext=radial_ticktext,
                tickfont=dict(size=9, color="#64748b"),
                gridcolor="#e2e8f0",
            ),
            angularaxis=dict(
                direction="clockwise",
                rotation=90,  # Places Forecasted Dependent Variable squarely at 12 o'clock (top)
                tickfont=dict(size=9.5, color="#1e293b"),
                gridcolor="#e2e8f0",
            ),
        ),
        showlegend=False,
        margin=dict(l=82, r=82, t=42, b=34),
    )

    summary = {
        "price_fmt": price_fmt,
        "price_table_fmt": format_value_with_standing(
            price_fmt, price_val, price_stats, scale_mode
        ),
        "price_quarter": forecast_quarter or "N/A",
        "price_range_fmt": price_range_fmt,
        "crime_fmt": crime_fmt,
        "crime_table_fmt": format_value_with_standing(
            crime_fmt, crime_val, crime_stats, scale_mode
        ),
        "crime_year": str(crime_year) if crime_year is not None else "N/A",
        "crime_range_fmt": crime_range_fmt,
        "rpp_fmt": rpp_fmt,
        "rpp_table_fmt": format_value_with_standing(
            rpp_fmt, rpp_val, rpp_stats, scale_mode
        ),
        "rpp_year": str(rpp_year) if rpp_year is not None else "N/A",
        "rpp_range_fmt": rpp_range_fmt,
        "delay_fmt": delay_fmt,
        "delay_table_fmt": format_value_with_standing(
            delay_fmt, delay_val, delay_stats, scale_mode
        ),
        "delay_year": str(delay_year) if delay_year is not None else "N/A",
        "delay_range_fmt": delay_range_fmt,
        "unemp_fmt": unemp_fmt,
        "unemp_table_fmt": format_value_with_standing(
            unemp_fmt, unemp_val, unemp_stats, scale_mode
        ),
        "unemp_quarter": unemp_quarter or "N/A",
        "unemp_range_fmt": unemp_range_fmt,
        "missing_variables": missing_variables,
    }
    return fig, summary

def format_year_ranges(years: list[int]) -> str:
    """Format integer years into compact contiguous ranges (e.g., '2000–2009, 2024')."""
    if not years:
        return ""
    sorted_yrs = sorted(set(int(y) for y in years))
    ranges: list[str] = []
    start = prev = sorted_yrs[0]
    for yr in sorted_yrs[1:]:
        if yr == prev + 1:
            prev = yr
        else:
            ranges.append(f"{start}–{prev}" if start != prev else str(start))
            start = prev = yr
    ranges.append(f"{start}–{prev}" if start != prev else str(start))
    return ", ".join(ranges)

def build_fred_series_entries(
    fred_series: list[tuple[str, str]],
    group_headers: list[str],
) -> list[tuple[str, list[str] | None]]:
    """Group matching FRED series under alphabetical dropdown headers alongside standalone entries."""
    sorted_headers = sorted(group_headers, key=str.lower)
    match_order = sorted(sorted_headers, key=len, reverse=True)
    grouped: dict[str, list[tuple[str, str]]] = {h: [] for h in sorted_headers}
    standalone: list[tuple[str, str]] = []

    for title, code in fred_series:
        title_lower = title.lower()
        matched_header = next(
            (h for h in match_order if h.lower() in title_lower),
            None,
        )
        if matched_header is not None:
            grouped[matched_header].append((title, code))
        else:
            standalone.append((title, code))

    combined: list[tuple[str, str, list[str] | None]] = []
    for header in sorted_headers:
        items = grouped[header]
        if items:
            items.sort(key=lambda item: (item[0].lower(), item[1].lower()))
            formatted_items = [f"{title} ({code})" for title, code in items]
            combined.append((header.lower(), header, formatted_items))

    for title, code in standalone:
        combined.append((title.lower(), f"{title} ({code})", None))

    combined.sort(key=lambda item: (item[0], item[1].lower()))
    return [(label, items) for _, label, items in combined]

def format_history_readout(quarters: int, max_quarters: int) -> str:
    years = quarters / 4.0
    max_years = max_quarters / 4.0
    return (
        f"{quarters} quarters ({years:.2f} yrs)  |  "
        f"Max non-NA: {max_quarters} quarters ({max_years:.2f} yrs)"
    )


def format_wrapped_plotly_title(
    main_title: str,
    subtitle: str | None = None,
    max_line_chars: int = 72,
) -> tuple[str, int]:
    """Wrap Plotly title and optional subtitle onto explicit <br>-separated lines."""
    lines = textwrap.wrap(main_title, width=max_line_chars) or [main_title]
    if subtitle:
        sub_lines = textwrap.wrap(subtitle, width=max_line_chars) or [subtitle]
        lines.extend(
            f"<span style='font-size: 13px; color: #475569;'>{line}</span>"
            for line in sub_lines
        )
    return "<br>".join(lines), len(lines)


def normalize_to_all_metro_range(
    value: float | None,
    min_val: float | None,
    max_val: float | None,
) -> float:
    """Scale value into [0.0, 100.0] using global min/max across all metros."""
    if value is None or min_val is None or max_val is None:
        return 0.0
    if max_val <= min_val:
        return 50.0
    scaled = ((value - min_val) / (max_val - min_val)) * 100.0
    return max(0.0, min(100.0, scaled))


def build_compare_history_figure(
    slot_region_ids: list[int],
    dependent_variable: str,
    metric_key: str,
) -> go.Figure:
    """Build a multi-metro historical (and forecasted for price) line chart."""
    var_label = VARIABLE_OPTIONS.get(dependent_variable, dependent_variable)
    is_rental = "rental" in dependent_variable

    metric_configs: dict[str, dict] = {
        "price": {
            "title": f"Historical & Forecasted {var_label} — Selected Metros",
            "x_title": "Quarter",
            "y_title": "Monthly Rent ($)" if is_rental else "Home Price ($)",
            "tickprefix": "$",
            "ticksuffix": "",
            "tickformat": ",.0f",
            "val_fmt": lambda v: f"${v:,.2f}{'/mo' if is_rental else ''}",
        },
        "population": {
            "series_key": "population_series",
            "title": "Total Population (Annual) — Selected Metros",
            "x_title": "Year",
            "y_title": "Total Population",
            "tickprefix": "",
            "ticksuffix": "",
            "tickformat": ",.0f",
            "val_fmt": lambda v: f"{v:,.0f}",
        },
        "crime": {
            "series_key": "crime_series",
            "title": "Total Crime per 100,000 (Annual) — Selected Metros",
            "x_title": "Year",
            "y_title": "Total Crime per 100,000",
            "tickprefix": "",
            "ticksuffix": "",
            "tickformat": ",.0f",
            "val_fmt": lambda v: f"{v:,.1f} / 100k",
        },
        "rpp": {
            "series_key": "rpp_series",
            "title": "Regional Price Parities: All Items (Annual Q1) — Selected Metros",
            "x_title": "Year (Q1)",
            "y_title": "Regional Price Parity (U.S. = 100%)",
            "tickprefix": "",
            "ticksuffix": "",
            "tickformat": ".1f",
            "val_fmt": lambda v: f"{v:.2f}%",
        },
        "irpd": {
            "series_key": "irpd_series",
            "title": "Implicit Regional Price Deflator (Annual) — Selected Metros",
            "x_title": "Year",
            "y_title": "Index (U.S. 2017 = 100)",
            "tickprefix": "",
            "ticksuffix": "",
            "tickformat": ".1f",
            "val_fmt": lambda v: f"{v:.2f}",
        },
        "delay": {
            "series_key": "delay_series",
            "title": "Annual Hours of Delay per Auto Commuter (Annual Q1) — Selected Metros",
            "x_title": "Year (Q1)",
            "y_title": "Annual Delay Hours / Auto Commuter",
            "tickprefix": "",
            "ticksuffix": " hrs",
            "tickformat": ",.0f",
            "val_fmt": lambda v: f"{v:.1f} hrs",
        },
        "unemployment": {
            "series_key": "unemp_series",
            "title": "Unemployment Rate Average (Quarterly) — Selected Metros",
            "x_title": "Quarter",
            "y_title": "Unemployment Rate (%)",
            "tickprefix": "",
            "ticksuffix": "%",
            "tickformat": ".1f",
            "val_fmt": lambda v: f"{v:.2f}%",
        },
        "bps_units_1_unit": {
            "series_key": "bps_1_unit_series",
            "title": "BPS New Privately Owned Housing Units Authorized: 1 Unit (Quarterly) — Selected Metros",
            "x_title": "Quarter",
            "y_title": "Authorized Housing Units (1 Unit)",
            "tickprefix": "",
            "ticksuffix": "",
            "tickformat": ",.0f",
            "val_fmt": lambda v: f"{v:,.0f} units",
        },
        "bps_units_5_units": {
            "series_key": "bps_5_units_series",
            "title": "BPS New Privately Owned Housing Units Authorized: 5 Units (Quarterly) — Selected Metros",
            "x_title": "Quarter",
            "y_title": "Authorized Housing Units (5 Units)",
            "tickprefix": "",
            "ticksuffix": "",
            "tickformat": ",.0f",
            "val_fmt": lambda v: f"{v:,.0f} units",
        },
    }

    cfg = metric_configs.get(metric_key, metric_configs["price"])
    fig = go.Figure()
    all_y_vals: list[float] = []

    if metric_key == "price":
        metro_traces: list[dict] = []
        all_quarters_set: set[str] = set()
        forecast_quarters_set: set[str] = set()

        for idx, rid in enumerate(slot_region_ids):
            line_color, _ = SPIDER_PALETTE[idx % len(SPIDER_PALETTE)]
            city_base_label = CITY_OPTIONS.get(rid, f"Region {rid}")
            display_title = (
                f"{city_base_label} (Primary)" if idx == 0 else city_base_label
            )

            max_q = repo.get_available_historical_count(rid, dependent_variable)
            hist_df = (
                repo.get_historical_observations(rid, dependent_variable, limit=max_q)
                if max_q > 0
                else pd.DataFrame(columns=["dt", "quarter", "value"])
            )
            best_model, best_preds = repo.get_best_model_predictions(
                rid, dependent_variable
            )

            hist_points: list[tuple[str, float]] = []
            if not hist_df.empty:
                hist_sorted = (
                    hist_df.sort_values("dt")
                    if "dt" in hist_df.columns
                    else hist_df.sort_values("quarter")
                )
                for _, row in hist_sorted.iterrows():
                    if pd.notna(row["value"]):
                        q_str = str(row["quarter"])
                        val = float(row["value"])
                        hist_points.append((q_str, val))
                        all_quarters_set.add(q_str)
                        all_y_vals.append(val)

            pred_points: list[tuple[str, float]] = []
            if best_preds is not None and not best_preds.empty:
                preds_sorted = (
                    best_preds.sort_values("dt")
                    if "dt" in best_preds.columns
                    else best_preds.sort_values("quarter")
                )
                for _, row in preds_sorted.iterrows():
                    if pd.notna(row["predicted_value"]):
                        q_str = str(row["quarter"])
                        val = float(row["predicted_value"])
                        pred_points.append((q_str, val))
                        all_quarters_set.add(q_str)
                        forecast_quarters_set.add(q_str)
                        all_y_vals.append(val)

            metro_traces.append(
                {
                    "idx": idx,
                    "title": display_title,
                    "color": line_color,
                    "best_model": best_model or "Best Model",
                    "hist_points": hist_points,
                    "pred_points": pred_points,
                }
            )

        if not all_y_vals:
            empty_fig = go.Figure()
            empty_fig.add_annotation(
                text="No Historical or Forecast Price Data Available for Selected Metros",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16, color="#64748b"),
            )
            empty_fig.update_layout(
                title=cfg["title"],
                template="plotly_white",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                margin=dict(l=55, r=25, t=55, b=45),
            )
            return empty_fig

        ordered_quarters = sorted(all_quarters_set)

        for item in metro_traces:
            idx = item["idx"]
            title = item["title"]
            color = item["color"]
            best_model = item["best_model"]
            hist_points = item["hist_points"]
            pred_points = item["pred_points"]
            group_id = f"metro_{idx}"

            if hist_points:
                hx = [p[0] for p in hist_points]
                hy = [p[1] for p in hist_points]
                h_hover = [
                    (
                        f"<b>{title}</b><br>"
                        f"Quarter: {q} (Historical Actual)<br>"
                        f"{var_label}: {cfg['val_fmt'](v)}"
                    )
                    for q, v in hist_points
                ]
                fig.add_trace(
                    go.Scatter(
                        x=hx,
                        y=hy,
                        mode="lines+markers",
                        name=title,
                        legendgroup=group_id,
                        line=dict(color=color, width=2.8, dash="solid"),
                        marker=dict(
                            size=8 if idx == 0 else 6,
                            color=color,
                            symbol="hexagon-open-dot" if idx == 0 else "circle",
                        ),
                        hovertext=h_hover,
                        hovertemplate="%{hovertext}<extra></extra>",
                    )
                )

            if pred_points:
                if hist_points:
                    bridge_q, bridge_v = hist_points[-1]
                    fx = [bridge_q] + [p[0] for p in pred_points]
                    fy = [bridge_v] + [p[1] for p in pred_points]
                    f_hover = [
                        (
                            f"<b>{title}</b><br>"
                            f"Quarter: {bridge_q} (Historical Actual)<br>"
                            f"{var_label}: {cfg['val_fmt'](bridge_v)}"
                        )
                    ] + [
                        (
                            f"<b>{title}</b><br>"
                            f"Quarter: {q} (Forecast — {best_model})<br>"
                            f"{var_label}: {cfg['val_fmt'](v)}"
                        )
                        for q, v in pred_points
                    ]
                else:
                    fx = [p[0] for p in pred_points]
                    fy = [p[1] for p in pred_points]
                    f_hover = [
                        (
                            f"<b>{title}</b><br>"
                            f"Quarter: {q} (Forecast — {best_model})<br>"
                            f"{var_label}: {cfg['val_fmt'](v)}"
                        )
                        for q, v in pred_points
                    ]

                fig.add_trace(
                    go.Scatter(
                        x=fx,
                        y=fy,
                        mode="lines+markers",
                        name=f"{title} (Forecast)",
                        legendgroup=group_id,
                        showlegend=not bool(hist_points),
                        line=dict(color=color, width=2.8, dash="dash"),
                        marker=dict(
                            size=8,
                            color=color,
                            symbol="diamond",
                            line=dict(width=1, color="white"),
                        ),
                        hovertext=f_hover,
                        hovertemplate="%{hovertext}<extra></extra>",
                    )
                )

        if forecast_quarters_set:
            first_fc_q = min(forecast_quarters_set)
            if first_fc_q in ordered_quarters:
                fc_idx = ordered_quarters.index(first_fc_q)
                if fc_idx > 0:
                    fig.add_vline(
                        x=fc_idx - 0.5,
                        line_width=1.5,
                        line_dash="dot",
                        line_color="#64748b",
                        annotation_text="Forecast Start",
                        annotation_position="top right",
                        annotation_font=dict(size=11, color="#475569"),
                    )

        max_y = max(all_y_vals)
        fig.update_layout(
            title=cfg["title"],
            template="plotly_white",
            xaxis=dict(
                title=cfg["x_title"],
                type="category",
                categoryorder="array",
                categoryarray=ordered_quarters,
            ),
            yaxis=dict(
                title=cfg["y_title"],
                rangemode="tozero",
                range=[0, max_y * 1.08 if max_y > 0 else 1],
                tickprefix=cfg["tickprefix"],
                ticksuffix=cfg["ticksuffix"],
                tickformat=cfg["tickformat"],
            ),
            hovermode="closest",
            legend_title_text="Metro Area (Solid: Actual, Dashed: Forecast)",
            margin=dict(l=65, r=25, t=55, b=45),
        )
        return fig

    # Historical factor series from COMPARE_DATASET
    metros_data = COMPARE_DATASET.get("metros", {})
    series_key = cfg["series_key"]
    all_periods_set: set = set()
    per_metro_entries: list[tuple[int, str, str, list[tuple]]] = []

    for idx, rid in enumerate(slot_region_ids):
        line_color, _ = SPIDER_PALETTE[idx % len(SPIDER_PALETTE)]
        city_base_label = CITY_OPTIONS.get(rid, f"Region {rid}")
        display_title = (
            f"{city_base_label} (Primary)" if idx == 0 else city_base_label
        )
        raw_entries = metros_data.get(rid, {}).get(series_key, [])
        clean_entries = sorted(
            [(p, float(v)) for p, v in raw_entries if v is not None],
            key=lambda item: item[0],
        )
        for p, v in clean_entries:
            all_periods_set.add(p)
            all_y_vals.append(v)
        per_metro_entries.append((idx, display_title, line_color, clean_entries))

    us_irpd_entries: list[tuple[int, float]] = []
    if metric_key == "irpd":
        raw_us_irpd = COMPARE_DATASET.get("us_irpd_series", [])
        us_irpd_entries = sorted(
            [(int(p), float(v)) for p, v in raw_us_irpd if v is not None],
            key=lambda item: item[0],
        )
        for p, v in us_irpd_entries:
            all_periods_set.add(p)
            all_y_vals.append(v)

    if not all_y_vals:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="No Historical Data Available for Selected Metros",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16, color="#64748b"),
        )
        empty_fig.update_layout(
            title=cfg["title"],
            template="plotly_white",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=55, r=25, t=55, b=45),
        )
        return empty_fig

    ordered_periods = [str(p) for p in sorted(all_periods_set)]

    for idx, title, color, entries in per_metro_entries:
        if not entries:
            continue
        x_vals = [str(p) for p, _ in entries]
        y_vals = [v for _, v in entries]
        hover_texts = [
            (
                f"<b>{title}</b><br>"
                f"{cfg['x_title']}: {p}<br>"
                f"Value: {cfg['val_fmt'](v)}"
            )
            for p, v in entries
        ]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=title,
                line=dict(color=color, width=2.8),
                marker=dict(
                    size=9 if idx == 0 else 7,
                    color=color,
                    symbol="hexagon-open-dot" if idx == 0 else "circle",
                    line=dict(width=1, color="white"),
                ),
                hovertext=hover_texts,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    if metric_key == "irpd" and us_irpd_entries:
        us_x = [str(p) for p, _ in us_irpd_entries]
        us_y = [v for _, v in us_irpd_entries]
        us_hover = [
            (
                f"<b>U.S. Index (2017 = 100)</b><br>"
                f"{cfg['x_title']}: {p}<br>"
                f"Value: {cfg['val_fmt'](v)}"
            )
            for p, v in us_irpd_entries
        ]
        fig.add_trace(
            go.Scatter(
                x=us_x,
                y=us_y,
                mode="lines+markers",
                name="U.S. Index (2017 = 100)",
                line=dict(color="#475569", width=2.2, dash="dash"),
                marker=dict(size=6, color="#475569", line=dict(width=1, color="white")),
                hovertext=us_hover,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    if metric_key in {"rpp", "irpd"}:
        included_vals = all_y_vals + ([100.0] if metric_key == "rpp" else [])
        data_min = min(included_vals)
        data_max = max(included_vals)
        span = data_max - data_min
        buffer = max(span * 0.15, 1.0) if span > 0 else 2.0
        y_axis_cfg = dict(
            title=cfg["y_title"],
            range=[data_min - buffer, data_max + buffer],
            tickprefix=cfg["tickprefix"],
            ticksuffix=cfg["ticksuffix"],
            tickformat=cfg["tickformat"],
        )
        if metric_key == "rpp":
            fig.add_hline(
                y=100.0,
                line_width=1.8,
                line_dash="dash",
                line_color="#475569",
                annotation_text="U.S. Average",
                annotation_position="top left",
                annotation_font=dict(size=11, color="#334155"),
            )
    else:
        max_y = max(all_y_vals)
        y_axis_cfg = dict(
            title=cfg["y_title"],
            rangemode="tozero",
            range=[0, max_y * 1.08 if max_y > 0 else 1],
            tickprefix=cfg["tickprefix"],
            ticksuffix=cfg["ticksuffix"],
            tickformat=cfg["tickformat"],
        )

    fig.update_layout(
        title=cfg["title"],
        template="plotly_white",
        xaxis=dict(
            title=cfg["x_title"],
            type="category",
            categoryorder="array",
            categoryarray=ordered_periods,
        ),
        yaxis=y_axis_cfg,
        hovermode="closest",
        legend_title_text="Metro Area",
        margin=dict(l=65, r=25, t=55, b=45),
    )
    return fig

def calculate_monthly_home_payment(
    home_price: float,
    annual_mortgage_rate_pct: float,
    annual_property_tax_pct: float,
    monthly_hoa_fee: float = 0.0,
) -> float:
    """Estimate monthly home payment: 30-yr 80% LTV P&I + property tax + 1.5% annual maint/util + HOA."""
    loan_amount = home_price * 0.80
    monthly_interest_rate = (annual_mortgage_rate_pct / 100.0) / 12.0
    num_payments = 30 * 12

    if monthly_interest_rate > 0:
        compound_factor = (1.0 + monthly_interest_rate) ** num_payments
        monthly_pi = loan_amount * (monthly_interest_rate * compound_factor) / (compound_factor - 1.0)
    else:
        monthly_pi = loan_amount / num_payments

    monthly_property_tax = (home_price * (annual_property_tax_pct / 100.0)) / 12.0
    monthly_maintenance_utilities = (home_price * 0.015) / 12.0
    return monthly_pi + monthly_property_tax + monthly_maintenance_utilities + monthly_hoa_fee


def calculate_minimum_after_tax_income(
    monthly_housing_payment: float,
    fixed_costs: float,
    retirement_pct: float,
    everything_else_pct: float,
) -> float | None:
    """Compute required monthly after-tax income; returns None if allocations >= 100%."""
    remaining_share = 1.0 - (retirement_pct + everything_else_pct) / 100.0
    if remaining_share <= 0:
        return None
    return (monthly_housing_payment + fixed_costs) / remaining_share


def compute_affordability_series(
    region_id: int,
    state_abbr: str,
    dependent_variable: str,
    annual_mortgage_rate_pct: float | None,
    annual_property_tax_pct: float | None,
) -> tuple[str | None, str | None, bool, list[dict]]:
    """Compute quarterly affordability metrics shared by both the line chart and tables."""
    obs_count = repo.get_insufficient_data_count(region_id, dependent_variable)
    if obs_count is not None:
        return None, f"Insufficient Data ({obs_count} Observations, 32 needed)", False, []

    best_model, best_preds = repo.get_best_model_predictions(region_id, dependent_variable)
    if best_model is None or best_preds.empty:
        return best_model, "No Forecast Data Available", False, []

    is_home = dependent_variable in HOME_DEPENDENT_VARIABLES
    if is_home and (annual_mortgage_rate_pct is None or annual_property_tax_pct is None):
        return best_model, "Missing state property tax rate or MORTGAGE30US rate.", is_home, []

    if repo.get_tax_schedule(state_abbr, state.filing_status) is None:
        return best_model, f"Missing 2026 federal/state income tax schedule for {state_abbr}.", is_home, []

    if dependent_variable == "condo_co_op_home_price":
        monthly_hoa_fee = state.condo_hoa_fee_amt
    elif dependent_variable == "single_family_home_price":
        monthly_hoa_fee = state.single_family_hoa_fee_amt
    else:
        monthly_hoa_fee = 0.0

    records: list[dict] = []
    for _, row in best_preds.iterrows():
        q_label = str(row["quarter"])
        price = float(row["predicted_value"])

        if is_home:
            monthly_housing_cost = calculate_monthly_home_payment(
                home_price=price,
                annual_mortgage_rate_pct=float(annual_mortgage_rate_pct),
                annual_property_tax_pct=float(annual_property_tax_pct),
                monthly_hoa_fee=monthly_hoa_fee,
            )
            payment_str: str | None = f"${monthly_housing_cost:,.2f}"
        else:
            monthly_housing_cost = price
            payment_str = None

        min_after_tax_monthly = calculate_minimum_after_tax_income(
            monthly_housing_payment=monthly_housing_cost,
            fixed_costs=state.debt_repayment_amt,
            retirement_pct=state.retirement_contribution_pct,
            everything_else_pct=state.everything_else_pct,
        )
        tax_est = repo.estimate_pre_tax_income(
            monthly_after_tax_income=min_after_tax_monthly,
            state=state_abbr,
            filing_status=state.filing_status,
        )

        min_pre_tax_monthly = tax_est["monthly_pre_tax_income"] if tax_est is not None else None
        min_pre_tax_annual = tax_est["annual_pre_tax_income"] if tax_est is not None else None
        effective_tax_rate_pct = tax_est["effective_tax_rate_pct"] if tax_est is not None else None

        records.append(
            {
                "quarter": q_label,
                "price": price,
                "price_str": f"${price:,.2f}",
                "monthly_housing_cost": monthly_housing_cost,
                "payment_str": payment_str,
                "min_after_tax_monthly": min_after_tax_monthly,
                "min_after_tax_annual": (
                    min_after_tax_monthly * 12.0 if min_after_tax_monthly is not None else None
                ),
                "after_tax_str": format_monthly_and_annual_income(min_after_tax_monthly),
                "min_pre_tax_monthly": min_pre_tax_monthly,
                "min_pre_tax_annual": min_pre_tax_annual,
                "pre_tax_str": format_monthly_and_annual_income(min_pre_tax_monthly),
                "effective_tax_rate_pct": effective_tax_rate_pct,
            }
        )

    return best_model, None, is_home, records

def compute_benchmark_line_annotations(
    benchmarks: list[dict],
    series_y_values: list[list[float]],
    ordered_quarters: list[str],
    chart_height_px: int = 430,
    chart_width_px: int = 900,
) -> tuple[list[float], list[dict]]:
    """
    Compute y-axis bounds [y_min, y_max] and collision-free Plotly annotations
    for horizontal reference lines (2025 ACS S1901 median incomes).

    Placement priority per benchmark line:
      1. Directly below the horizontal line (no arrow) if clear of all data curves,
         other reference lines, and existing labels.
      2. Directly above the horizontal line (no arrow) if clear.
      3. Nearest open whitespace (preferring minimal vertical distance from the line)
         with a connecting line/arrow pointing directly to the associated reference line.
    """
    bench_vals = [float(b["value"]) for b in benchmarks]
    all_y = [y for ys in series_y_values for y in ys if y is not None] + bench_vals
    raw_min = min(all_y)
    raw_max = max(all_y)
    raw_span = max(raw_max - raw_min, max(bench_vals) * 0.15, 5000.0)

    y_min = max(0.0, raw_min - raw_span * 0.18)
    y_max = raw_max + raw_span * 0.16

    plot_height_px = max(chart_height_px - 135, 180)
    plot_width_px = max(chart_width_px - 110, 320)
    n_cats = max(len(ordered_quarters), 1)

    def _x_to_paper(x_idx: float) -> float:
        return (x_idx + 0.5) / n_cats

    def _paper_to_x(p_x: float) -> float:
        return p_x * n_cats - 0.5

    # Build piecewise-linear segments in (paper_x, data_y) for every plotted series
    segments: list[tuple[float, float, float, float]] = []
    for ys in series_y_values:
        pts: list[tuple[float, float]] = []
        for idx, y_val in enumerate(ys):
            if y_val is not None:
                pts.append((_x_to_paper(float(idx)), float(y_val)))
        if len(pts) == 1:
            px0, py0 = pts[0]
            segments.append((max(0.0, px0 - 0.04), py0, min(1.0, px0 + 0.04), py0))
        else:
            for i in range(len(pts) - 1):
                segments.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))

    def _estimate_box_width_paper(text: str) -> float:
        est_px = len(text) * 6.1 + 16.0
        return min(0.68, max(0.24, est_px / plot_width_px))

    # Placed label boxes stored in (paper_x0, paper_x1, data_y0, data_y1)
    placed_boxes: list[tuple[float, float, float, float]] = []

    def _box_is_clear(
        px0: float,
        px1: float,
        by0: float,
        by1: float,
        cur_y_min: float,
        cur_y_max: float,
        own_val: float,
    ) -> bool:
        y_span = max(cur_y_max - cur_y_min, 1.0)
        line_pad_y = y_span * (8.0 / plot_height_px)
        other_ref_pad_y = y_span * (5.0 / plot_height_px)
        own_ref_pad_y = y_span * (2.5 / plot_height_px)
        box_pad_y = y_span * (4.0 / plot_height_px)
        box_pad_x = 0.012

        # 1. Keep inside vertical plot area
        if by0 < cur_y_min + y_span * (4.0 / plot_height_px):
            return False
        if by1 > cur_y_max - y_span * (4.0 / plot_height_px):
            return False

        # 2. Avoid overlapping any horizontal ACS reference line
        for r_val in bench_vals:
            pad = own_ref_pad_y if abs(r_val - own_val) < 1e-6 else other_ref_pad_y
            if (by0 - pad) <= r_val <= (by1 + pad):
                return False

        # 3. Avoid overlapping any previously placed label box
        for ox0, ox1, oy0, oy1 in placed_boxes:
            x_overlap = (px0 - box_pad_x) < ox1 and (px1 + box_pad_x) > ox0
            y_overlap = (by0 - box_pad_y) < oy1 and (by1 + box_pad_y) > oy0
            if x_overlap and y_overlap:
                return False

        # 4. Avoid overlapping any plotted data series segment within [px0, px1]
        for sx0, sy0, sx1, sy1 in segments:
            seg_min_x = min(sx0, sx1)
            seg_max_x = max(sx0, sx1)
            ov_x0 = max(px0 - box_pad_x, seg_min_x)
            ov_x1 = min(px1 + box_pad_x, seg_max_x)
            if ov_x0 > ov_x1:
                continue

            if abs(sx1 - sx0) < 1e-9:
                seg_y_lo = min(sy0, sy1)
                seg_y_hi = max(sy0, sy1)
            else:
                t0 = (ov_x0 - sx0) / (sx1 - sx0)
                t1 = (ov_x1 - sx0) / (sx1 - sx0)
                ya = sy0 + t0 * (sy1 - sy0)
                yb = sy0 + t1 * (sy1 - sy0)
                seg_y_lo = min(ya, yb)
                seg_y_hi = max(ya, yb)

            if (seg_y_lo - line_pad_y) <= by1 and (seg_y_hi + line_pad_y) >= by0:
                return False

        return True

    annotations: list[dict] = []
    base_font = dict(size=10.5, color="#1e293b")

    for b in sorted(benchmarks, key=lambda item: float(item["value"]), reverse=True):
        val = float(b["value"])
        label_text = str(b["label"])
        line_color = str(b.get("color", "#334155"))
        box_w = _estimate_box_width_paper(label_text)

        y_span = max(y_max - y_min, 1.0)
        box_h = y_span * (20.0 / plot_height_px)
        adj_gap = y_span * (3.5 / plot_height_px)

        x_candidates: list[tuple[float, float, str]] = [
            (0.01, min(0.99, 0.01 + box_w), "left"),
            (max(0.01, 0.99 - box_w), 0.99, "right"),
            (max(0.01, 0.5 - box_w * 0.5), min(0.99, 0.5 + box_w * 0.5), "center"),
        ]

        placed = False

        # Step 1: Try directly BELOW the horizontal line (no arrow)
        for px0, px1, x_anchor in x_candidates:
            by1 = val - adj_gap
            by0 = by1 - box_h
            if _box_is_clear(px0, px1, by0, by1, y_min, y_max, val):
                x_pos = (
                    px0
                    if x_anchor == "left"
                    else (px1 if x_anchor == "right" else 0.5 * (px0 + px1))
                )
                annotations.append(
                    dict(
                        text=label_text,
                        xref="paper",
                        x=x_pos,
                        xanchor=x_anchor,
                        yref="y",
                        y=val,
                        yanchor="top",
                        yshift=-3,
                        showarrow=False,
                        font=base_font,
                        bgcolor="rgba(255, 255, 255, 0.88)",
                        borderpad=2,
                    )
                )
                placed_boxes.append((px0, px1, by0, by1))
                placed = True
                break

        if placed:
            continue

        # Step 2: Try directly ABOVE the horizontal line (no arrow)
        for px0, px1, x_anchor in x_candidates:
            by0 = val + adj_gap
            by1 = by0 + box_h
            if _box_is_clear(px0, px1, by0, by1, y_min, y_max, val):
                x_pos = (
                    px0
                    if x_anchor == "left"
                    else (px1 if x_anchor == "right" else 0.5 * (px0 + px1))
                )
                annotations.append(
                    dict(
                        text=label_text,
                        xref="paper",
                        x=x_pos,
                        xanchor=x_anchor,
                        yref="y",
                        y=val,
                        yanchor="bottom",
                        yshift=3,
                        showarrow=False,
                        font=base_font,
                        bgcolor="rgba(255, 255, 255, 0.88)",
                        borderpad=2,
                    )
                )
                placed_boxes.append((px0, px1, by0, by1))
                placed = True
                break

        if placed:
            continue

        # Step 3: Both up and down overlap — relocate to nearest open whitespace with a connecting arrow
        def _search_whitespace(
            cur_y_min: float, cur_y_max: float
        ) -> tuple[float, float, float, float, float, str] | None:
            cur_span = max(cur_y_max - cur_y_min, 1.0)
            cur_box_h = cur_span * (21.0 / plot_height_px)
            step_y = cur_span * (4.0 / plot_height_px)
            n_steps = int(cur_span / max(step_y, 1e-6)) + 2

            found: tuple[float, float, float, float, float, str] | None = None
            for x_rank, (px0, px1, x_anchor) in enumerate(x_candidates):
                for s in range(1, n_steps + 1):
                    for direction in (-1.0, 1.0):
                        center_y = val + direction * s * step_y
                        by0 = center_y - 0.5 * cur_box_h
                        by1 = center_y + 0.5 * cur_box_h
                        if _box_is_clear(px0, px1, by0, by1, cur_y_min, cur_y_max, val):
                            v_dist = abs(center_y - val)
                            score = v_dist + x_rank * (cur_span * 0.015)
                            if found is None or score < found[0]:
                                found = (score, px0, px1, by0, by1, x_anchor)
                            break
            return found

        best_candidate = _search_whitespace(y_min, y_max)

        if best_candidate is None:
            for _ in range(4):
                expand_step = max(y_max - y_min, 1.0) * 0.16
                if val <= 0.5 * (y_min + y_max) and y_min > 0:
                    y_min = max(0.0, y_min - expand_step)
                else:
                    y_max = y_max + expand_step
                best_candidate = _search_whitespace(y_min, y_max)
                if best_candidate is not None:
                    break

        if best_candidate is not None:
            _, px0, px1, by0, by1, x_anchor = best_candidate
        else:
            y_span = max(y_max - y_min, 1.0)
            box_h = y_span * (21.0 / plot_height_px)
            px0, px1, x_anchor = 0.01, min(0.99, 0.01 + box_w), "left"
            by0 = y_max + y_span * 0.02
            by1 = by0 + box_h
            y_max = by1 + y_span * 0.05

        text_center_y = 0.5 * (by0 + by1)
        min_line_px = 0.5 / n_cats if n_cats > 1 else 0.5
        max_line_px = (n_cats - 0.5) / n_cats if n_cats > 1 else 0.5

        if x_anchor == "left":
            box_anchor_paper_x = px0
            tip_paper_x = min(px1 - 0.02, max(px0 + 0.04, min_line_px))
        elif x_anchor == "right":
            box_anchor_paper_x = px1
            tip_paper_x = max(px0 + 0.02, min(px1 - 0.04, max_line_px))
        else:
            box_anchor_paper_x = 0.5 * (px0 + px1)
            tip_paper_x = min(max_line_px, max(min_line_px, box_anchor_paper_x))

        box_yanchor = "bottom" if text_center_y > val else "top"
        box_edge_y = by0 if text_center_y > val else by1

        annotations.append(
            dict(
                text=label_text,
                xref="x",
                x=_paper_to_x(tip_paper_x),
                yref="y",
                y=val,
                axref="x",
                ax=_paper_to_x(box_anchor_paper_x),
                ayref="y",
                ay=box_edge_y,
                xanchor=x_anchor,
                yanchor=box_yanchor,
                showarrow=True,
                arrowhead=2,
                arrowsize=0.9,
                arrowwidth=1.4,
                arrowcolor=line_color,
                font=base_font,
                bgcolor="rgba(255, 255, 255, 0.94)",
                bordercolor=line_color,
                borderwidth=1,
                borderpad=3,
            )
        )
        placed_boxes.append((px0, px1, by0, by1))

    return [y_min, y_max], annotations


def build_affordability_income_figure(
    region_id: int,
    state_abbr: str,
    income_type: str,
    annual_mortgage_rate_pct: float | None,
    annual_property_tax_pct: float | None,
) -> go.Figure:
    """Line chart of Minimum After-Tax or Estimated Minimum Pre-Tax Income over the next 4 quarters."""
    city_label = CITY_OPTIONS.get(region_id, f"Region {region_id}")
    income_label = AFFORDABILITY_INCOME_OPTIONS.get(
        income_type, "Minimum After-Tax Income"
    )
    annual_key = (
        "min_pre_tax_annual" if income_type == "pre_tax" else "min_after_tax_annual"
    )

    acs_income_info = (
        repo.get_acs_median_incomes(region_id)
        if income_type == "pre_tax"
        else None
    )

    fig = go.Figure()
    ordered_quarters: list[str] = []
    all_plotted_y: list[float] = []
    series_y_values: list[list[float]] = []
    has_plotted_points = False

    for dep_var, var_label in VARIABLE_OPTIONS.items():
        best_model, status_msg, _, records = compute_affordability_series(
            region_id=region_id,
            state_abbr=state_abbr,
            dependent_variable=dep_var,
            annual_mortgage_rate_pct=annual_mortgage_rate_pct,
            annual_property_tax_pct=annual_property_tax_pct,
        )
        if status_msg is not None or not records:
            continue

        horizon_records = records[:4]
        x_vals: list[str] = []
        y_vals: list[float | None] = []
        valid_series_y: list[float] = []
        hover_texts: list[str] = []

        for r in horizon_records:
            q_label = r["quarter"]
            if q_label not in ordered_quarters:
                ordered_quarters.append(q_label)

            y_val = r[annual_key]
            if y_val is not None:
                has_plotted_points = True
                f_val = float(y_val)
                all_plotted_y.append(f_val)
                valid_series_y.append(f_val)

            hover_lines = [
                f"<b>{var_label}</b> ({q_label})",
                f"Best Model: {best_model}",
                f"Forecasted Price: {r['price_str']}",
            ]
            if r["payment_str"] is not None:
                hover_lines.append(f"Estimated Monthly Payment: {r['payment_str']}")
            hover_lines.append(f"Minimum After-Tax Income: {r['after_tax_str']}")
            hover_lines.append(f"Estimated Minimum Pre-Tax Income: {r['pre_tax_str']}")
            if r["effective_tax_rate_pct"] is not None:
                hover_lines.append(
                    f"Implied Effective Total Tax Rate (Fed + State + FICA): {r['effective_tax_rate_pct']:.2f}%"
                )

            x_vals.append(q_label)
            y_vals.append(y_val)
            hover_texts.append("<br>".join(hover_lines))

        if valid_series_y:
            series_y_values.append(valid_series_y)

        color = VARIABLE_COLORS.get(dep_var, "#2563eb")
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=var_label,
                line=dict(color=color, width=3.2),
                marker=dict(size=9, color=color, line=dict(width=1.5, color="white")),
                hovertext=hover_texts,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    if not has_plotted_points:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="No Plottable Income Forecast Data Available for Current Parameters",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=18, color="#64748b"),
        )
        empty_fig.update_layout(
            title=f"{income_label} (Next 4 Quarters) — {city_label}",
            template="plotly_white",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=40, r=20, t=60, b=40),
        )
        return empty_fig

    chart_title = f"{income_label} Across Housing & Rental Types (Next 4 Quarters) — {city_label}"
    y_min = min(all_plotted_y)
    y_max = max(all_plotted_y)
    y_pad = max((y_max - y_min) * 0.14, y_max * 0.08, 2500.0)
    y_axis_range = [max(0.0, y_min - y_pad), y_max + y_pad]
    has_acs_benchmarks = False

    # Add horizontal reference lines for 2025 ACS 1-Year Estimates Subject Table S1901 median incomes
    if income_type == "pre_tax" and acs_income_info is not None:
        fips_code = str(acs_income_info["area_fips_code"])
        acs_area_name = str(acs_income_info["acs_area_name"]) or city_label
        source_label = str(acs_income_info["source_label"])

        acs_specs = [
            (
                "married_couple_families_median_income",
                "Married-Couple Families Median Income",
                "#0f172a",
                "dash",
            ),
            (
                "households_median_income",
                "All Households Median Income",
                "#334155",
                "dot",
            ),
            (
                "nonfamily_households_median_income",
                "Nonfamily Households Median Income",
                "#475569",
                "dashdot",
            ),
        ]

        active_benchmarks: list[dict] = []
        for field_key, group_label, line_color, dash_style in acs_specs:
            raw_val = acs_income_info.get(field_key)
            if raw_val is None:
                continue

            median_val = float(raw_val)
            monthly_equiv = median_val / 12.0
            has_acs_benchmarks = True

            legend_name = f"2025 ACS S1901 {group_label}: ${median_val:,.0f}/yr"
            hover_detail = (
                f"<b>{group_label}: ${median_val:,.0f}/yr (${monthly_equiv:,.2f}/mo)</b><br>"
                f"Source: {source_label}<br>"
                f"Metro Area: {acs_area_name} (CBSA/FIPS {fips_code})"
            )

            fig.add_trace(
                go.Scatter(
                    x=ordered_quarters,
                    y=[median_val] * len(ordered_quarters),
                    mode="lines",
                    name=legend_name,
                    line=dict(color=line_color, width=2.2, dash=dash_style),
                    hovertext=[hover_detail] * len(ordered_quarters),
                    hovertemplate="%{hovertext}<extra></extra>",
                )
            )

            active_benchmarks.append(
                {
                    "value": median_val,
                    "color": line_color,
                    "label": f"2025 ACS S1901 {group_label}: ${median_val:,.0f}/yr",
                }
            )

        if active_benchmarks:
            y_axis_range, annotations = compute_benchmark_line_annotations(
                benchmarks=active_benchmarks,
                series_y_values=series_y_values,
                ordered_quarters=ordered_quarters,
                chart_height_px=430,
            )
            for ann in annotations:
                fig.add_annotation(**ann)

            chart_title = (
                f"{chart_title}<br>"
                f"<span style='font-size: 12px; color: #475569;'>"
                f"Horizontal Reference Lines: {source_label} — Median Pre-Tax Income for "
                f"{acs_area_name} (CBSA/FIPS {fips_code})"
                f"</span>"
            )

    fig.update_layout(
        title=chart_title,
        template="plotly_white",
        xaxis=dict(
            title="Quarter",
            type="category",
            categoryorder="array",
            categoryarray=ordered_quarters,
        ),
        yaxis=dict(
            title=f"Annual {income_label} ($/yr)",
            range=y_axis_range,
            tickprefix="$",
            tickformat=",.0f",
        ),
        hovermode="closest",
        hoverdistance=30,
        legend_title_text=(
            "Housing / Rental Series & 2025 ACS S1901 Medians"
            if has_acs_benchmarks
            else "Housing / Rental Series"
        ),
        margin=dict(l=60, r=25, t=78 if has_acs_benchmarks else 60, b=45),
    )
    return fig


@ui.refreshable
def render_affordability_analysis() -> None:
    """Renders the Lifestyle Affordability tab for the currently selected metro and budget parameters."""
    meta = METRO_LOOKUP.get(state.region_id, {})
    city_name = str(meta.get("city", "")).strip()
    state_abbr = str(meta.get("state", "")).strip()
    city_label = CITY_OPTIONS.get(state.region_id, str(state.region_id))

    tax_info = repo.get_state_property_tax(state_abbr)
    mortgage_info = repo.get_latest_mortgage_rate()
    income_tax_schedule = repo.get_tax_schedule(state_abbr, state.filing_status)
    acs_income_info = repo.get_acs_median_incomes(state.region_id)

    tax_rate_pct = tax_info["property_tax_rate_percent_2025"] if tax_info else None
    tax_city = tax_info["property_tax_city"] if tax_info else None
    mortgage_rate_pct = mortgage_info["rate_percent"] if mortgage_info else None
    mortgage_date = mortgage_info["date"] if mortgage_info else None
    filing_label = FILING_STATUS_OPTIONS.get(state.filing_status, state.filing_status)

    remaining_income_pct = 100.0 - (
        state.retirement_contribution_pct + state.everything_else_pct
    )

    with ui.column().classes("w-full gap-4"):
        # Context & Assumptions Summary Card
        with ui.card().classes("w-full bg-slate-50 border border-slate-200 shadow-none p-4"):
            with ui.row().classes("w-full justify-between items-center flex-wrap gap-2"):
                ui.label(
                    f"Lifestyle Affordability — {city_label}"
                ).classes("text-base font-bold text-slate-800")

                rate_parts = []
                if mortgage_rate_pct is not None:
                    rate_parts.append(
                        f"30-Yr Fixed Mortgage (MORTGAGE30US as of {mortgage_date}): {mortgage_rate_pct:.3f}%"
                    )
                if tax_rate_pct is not None:
                    rate_parts.append(
                        f"2025 Property Tax Rate ({state_abbr}): {tax_rate_pct:.3f}%"
                    )
                ui.label("  |  ".join(rate_parts)).classes(
                    "text-xs font-semibold text-blue-700"
                )

            tax_summary_str = (
                f"Filing Status: {filing_label} (2026 Federal Std. Ded.: "
                f"${income_tax_schedule['fed_standard_deduction']:,.0f}, "
                f"{state_abbr} Std. Ded.: ${income_tax_schedule['state_standard_deduction']:,.0f})"
                if income_tax_schedule is not None
                else f"Filing Status: {filing_label} (Tax Tables Not Loaded)"
            )

            ui.label(
                f"Active Monthly Budget Parameters — Fixed Costs: ${state.debt_repayment_amt:,.2f}/mo  |  "
                f"Roth Retirement / Savings: {state.retirement_contribution_pct:.1f}%  |  "
                f"Guilt-Free Spending: {state.everything_else_pct:.1f}%  |  "
                f"Available Housing + Fixed-Cost Share: {remaining_income_pct:.1f}%  |  "
                f"{tax_summary_str}  |  "
                f"Condo/Co-Op HOA: ${state.condo_hoa_fee_amt:,.2f}/mo  |  "
                f"Single Family HOA: ${state.single_family_hoa_fee_amt:,.2f}/mo"
            ).classes("text-xs text-slate-600 mt-1")

            if acs_income_info is not None:
                def _fmt_acs(val: float | None) -> str:
                    return f"${val:,.0f}/yr" if val is not None else "N/A"

                ui.label(
                    f"2025 ACS 1-Year Estimates Subject Table S1901 Median Pre-Tax Incomes "
                    f"({acs_income_info['acs_area_name']}, CBSA/FIPS {acs_income_info['area_fips_code']}) — "
                    f"All Households: {_fmt_acs(acs_income_info['households_median_income'])}  |  "
                    f"Married-Couple Families: {_fmt_acs(acs_income_info['married_couple_families_median_income'])}  |  "
                    f"Nonfamily Households: {_fmt_acs(acs_income_info['nonfamily_households_median_income'])}"
                ).classes("text-xs font-medium text-slate-700 mt-1")

            if tax_info is not None:
                if city_name.lower() != tax_city.lower():
                    with ui.card().classes(
                        "w-full bg-amber-50 border border-amber-200 shadow-none px-3 py-2 mt-2"
                    ):
                        ui.label(
                            f"Property Tax Reference Note: Property tax rates are matched by state ({state_abbr}). "
                            f"Because {city_name} is not the state benchmark municipality in state_mappings, "
                            f"this analysis uses the {state_abbr} rate of {tax_rate_pct:.3f}% derived from "
                            f"{tax_city}, {state_abbr}."
                        ).classes("text-xs text-amber-900")
                else:
                    ui.label(
                        f"Property Tax Reference Note: Matched to {state_abbr}; the benchmark city "
                        f"({tax_city}, {state_abbr}, {tax_rate_pct:.3f}%) matches the selected metro."
                    ).classes("text-xs text-slate-500 mt-1")

            if remaining_income_pct <= 0:
                with ui.card().classes(
                    "w-full bg-red-50 border border-red-200 shadow-none px-3 py-2 mt-2"
                ):
                    ui.label(
                        "Warning: Roth Retirement / Savings (%) plus Everything Else (%) is 100% or greater, "
                        "leaving no remaining after-tax income share for housing and fixed costs."
                    ).classes("text-xs font-medium text-red-800")

        # Income Trajectory Line Chart Card
        with ui.card().classes("w-full p-4"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-4 mb-2"):
                ui.label("Minimum Required Income to Relocate and Maintain Desired Lifestyle (Next 4 Quarters)").classes(
                    "text-base font-semibold text-slate-800"
                )

                def on_income_type_change(e) -> None:
                    if e.value is not None:
                        state.affordability_income_type = str(e.value)
                        render_affordability_analysis.refresh()

                ui.select(
                    options=AFFORDABILITY_INCOME_OPTIONS,
                    value=state.affordability_income_type,
                    label="Income Metric",
                    on_change=on_income_type_change,
                ).classes("w-72 bg-white")

            income_fig = build_affordability_income_figure(
                region_id=state.region_id,
                state_abbr=state_abbr,
                income_type=state.affordability_income_type,
                annual_mortgage_rate_pct=mortgage_rate_pct,
                annual_property_tax_pct=tax_rate_pct,
            )
            ui.plotly(income_fig).classes("w-full h-[430px]")

        # Expand / Collapse All Control (between the plot and the first table)
        affordability_group = ExpansionGroupController(
            state_map=state.affordability_table_expanded
        )
        with ui.row().classes("w-full justify-end"):
            affordability_group.make_button()

        # Four Dependent Variable Affordability Tables
        for dep_var, var_label in VARIABLE_OPTIONS.items():
            best_model, status_msg, columns, rows = build_affordability_table_data(
                region_id=state.region_id,
                state_abbr=state_abbr,
                dependent_variable=dep_var,
                annual_mortgage_rate_pct=mortgage_rate_pct,
                annual_property_tax_pct=tax_rate_pct,
            )
            with ui.card().classes("w-full p-2"):
                with affordability_group.add(
                    var_label,
                    value=state.affordability_table_expanded.get(dep_var, True),
                    key=dep_var,
                    caption=f"Best Model: {best_model}" if best_model else None,
                    header_classes="text-base font-semibold text-slate-800 px-4 py-3",
                ):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")
                        if status_msg is not None:
                            ui.label(status_msg).classes("text-sm text-amber-800 italic")
                        else:
                            ui.table(
                                columns=columns,
                                rows=rows,
                                row_key="_row_id",
                            ).props("flat bordered hide-bottom").classes("w-full")

        # Bottom Methodology Write-Up
        with (
            ui.card()
            .props('data-section="affordability-methodology"')
            .classes("w-full bg-slate-50 border border-slate-200 shadow-none p-4")
        ):
            ui.label("Methodology: Monthly Home Payment & Minimum Income Estimation").classes(
                "text-sm font-bold text-slate-800 mb-2"
            )
            with ui.column().classes("w-full gap-2.5 text-xs text-slate-600 leading-relaxed"):
                ui.label(
                    "For home purchase series (Condo / Co-op and Single Family Homes), the Estimated Monthly Payment "
                    "combines four components derived from each quarter's forecasted home price (P):"
                )

                with ui.column().classes("w-full gap-1.5 pl-4"):
                    ui.label(
                        "(1) Monthly Principal & Interest on a 30-year (360-month) fixed-rate loan assuming a 20% "
                        "down payment (loan principal = 0.80 × P) using the latest Freddie Mac 30-Year Fixed Rate "
                        "Mortgage Average (MORTGAGE30US) divided by 12."
                    )
                    ui.label(
                        "(2) Estimated Monthly Property Taxes, computed from the state-level 2025 effective property "
                        "tax rate (property_tax_rate_percent_2025 from state_mappings) applied to the forecasted home "
                        "price and divided by 12."
                    )
                    ui.label(
                        "(3) Monthly Maintenance & Utilities, estimated at 1.5% of the forecasted home price annually "
                        "(0.015 × P / 12)."
                    )
                    ui.label(
                        "(4) Monthly HOA Fees, using the user-specified Condo/Co-Op HOA fee for Condo / Co-op Home "
                        "Prices and the Single Family HOA fee for Single Family Home Prices."
                    )

                ui.label(
                    "For both home purchases and monthly rentals, Minimum After-Tax Income is calculated by adding "
                    "user-specified monthly Fixed Costs to the monthly housing payment (or forecasted monthly rent) "
                    "and dividing by the remaining after-tax budget share: 1 − (Retirement % + Everything Else %) / 100."
                )

                ui.label(
                    "Estimated Minimum Pre-Tax Income is then solved numerically from annualized Minimum After-Tax "
                    "Income (12×) using 2026 Federal and State progressive income tax brackets and standard deductions "
                    "for the selected metro's state and filing status (Single or Married Filing Jointly), plus 2026 "
                    "FICA employee payroll taxes (6.2% Social Security up to the $184,500 per-earner wage cap, 1.45% "
                    "base Medicare on all wages, and 0.9% Additional Medicare above $200,000 Single or $250,000 Married "
                    "Filing Jointly), excluding local municipal income taxes."
                )

                ui.label(
                    "On the Estimated Minimum Pre-Tax Income chart, the three horizontal reference lines display 2025 "
                    "median pre-tax annual incomes from the U.S. Census Bureau 2025 American Community Survey (ACS) "
                    "1-Year Estimates Subject Table S1901 for Married-Couple Families "
                    "(married_couple_families_median_income_dollars_est), All Households "
                    "(households_median_income_dollars_est), and Nonfamily Households "
                    "(nonfamily_households_median_income_dollars_est), matched to the selected metro area by "
                    "area_fips_code."
                )


def build_affordability_table_data(
    region_id: int,
    state_abbr: str,
    dependent_variable: str,
    annual_mortgage_rate_pct: float | None,
    annual_property_tax_pct: float | None,
) -> tuple[str | None, str | None, list[dict], list[dict]]:
    """Build (best_model, status_message, columns, rows) for a single dependent variable."""
    var_label = VARIABLE_OPTIONS.get(dependent_variable, dependent_variable)
    best_model, status_msg, is_home, records = compute_affordability_series(
        region_id=region_id,
        state_abbr=state_abbr,
        dependent_variable=dependent_variable,
        annual_mortgage_rate_pct=annual_mortgage_rate_pct,
        annual_property_tax_pct=annual_property_tax_pct,
    )
    if status_msg is not None:
        return best_model, status_msg, [], []

    columns: list[dict] = [
        {
            "name": "metric",
            "label": "Metric",
            "field": "metric",
            "align": "left",
            "sortable": False,
        }
    ]
    for idx, rec in enumerate(records):
        columns.append(
            {
                "name": f"q_{idx}",
                "label": rec["quarter"],
                "field": f"q_{idx}",
                "align": "right",
                "sortable": False,
            }
        )

    forecast_row: dict = {"_row_id": "forecast_price", "metric": f"Forecasted {var_label}"}
    payment_row: dict = {"_row_id": "monthly_payment", "metric": "Estimated Monthly Payment"}
    after_tax_row: dict = {"_row_id": "min_after_tax_income", "metric": "Minimum After-Tax Income"}
    pre_tax_row: dict = {"_row_id": "min_pre_tax_income", "metric": "Estimated Minimum Pre-Tax Income"}

    for idx, rec in enumerate(records):
        col_key = f"q_{idx}"
        forecast_row[col_key] = rec["price_str"]
        if is_home and rec["payment_str"] is not None:
            payment_row[col_key] = rec["payment_str"]
        after_tax_row[col_key] = rec["after_tax_str"]
        pre_tax_row[col_key] = rec["pre_tax_str"]

    rows = (
        [forecast_row, payment_row, after_tax_row, pre_tax_row]
        if is_home
        else [forecast_row, after_tax_row, pre_tax_row]
    )
    return best_model, None, columns, rows


def format_monthly_and_annual_income(monthly_income: float | None) -> str:
    """Format monthly income alongside its annualized (12x) amount."""
    if monthly_income is None:
        return "N/A"
    annual_income = monthly_income * 12.0
    return f"${annual_income:,.2f}/yr (${monthly_income:,.2f}/mo)"


def build_insufficient_data_figure(obs_count: int, city_label: str, var_label: str) -> go.Figure:
    """Render an empty figure displaying the exact insufficient data message."""
    message = f"Insufficient Data ({obs_count} Observations, 32 needed)"
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=22, color="#b91c1c", family="sans-serif"),
    )
    fig.update_layout(
        title=f"{var_label} Forecast — {city_label}",
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig

def build_predictions_figure(
    region_id: int,
    dependent_variable: str,
    historical_quarters: int,
) -> go.Figure:
    city_label = CITY_OPTIONS.get(region_id, f"Region {region_id}")
    var_label = VARIABLE_OPTIONS.get(dependent_variable, dependent_variable)
    y_axis_title = (
        "Monthly Rent ($)"
        if "rental" in dependent_variable
        else "Price ($)"
    )

    # 1. Check insufficient_data table first
    obs_count = repo.get_insufficient_data_count(region_id, dependent_variable)
    if obs_count is not None:
        return build_insufficient_data_figure(obs_count, city_label, var_label)

    # 2. Fetch non-NA historical quarters (bounded by slider) and quarterly forecasts
    hist_df = repo.get_historical_observations(
        region_id,
        dependent_variable,
        limit=historical_quarters,
    )
    pred_df = repo.get_predictions(region_id, dependent_variable)

    if pred_df.empty and hist_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No Forecast Data Available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color="#64748b"),
        )
        fig.update_layout(
            title=f"{var_label} Forecast — {city_label}",
            template="plotly_white",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    quarter_frames = []
    if not hist_df.empty:
        quarter_frames.append(hist_df[["dt", "quarter"]])
    if not pred_df.empty:
        quarter_frames.append(pred_df[["dt", "quarter"]])

    combined_quarters = (
        pd.concat(quarter_frames, ignore_index=True)
        .drop_duplicates(subset=["quarter"])
        .sort_values("dt")
    )
    ordered_quarters = combined_quarters["quarter"].tolist()
    forecast_start_quarter = (
        pred_df.sort_values("dt")["quarter"].iloc[0]
        if not pred_df.empty
        else ordered_quarters[0]
    )

    best_model = repo.get_best_model(region_id, dependent_variable)
    fig = go.Figure()

    # Plot historical actuals from city_data.db
    if not hist_df.empty:
        actual_count = len(hist_df)
        hist_label = f"Actual (Prior {actual_count} Qtrs / {actual_count / 4:.2f} Yrs)"
        fig.add_trace(
            go.Scatter(
                x=hist_df["quarter"],
                y=hist_df["value"],
                mode="lines+markers",
                name=hist_label,
                line=dict(color="#0f172a", width=3.2, dash="solid"),
                marker=dict(size=7, color="#0f172a", symbol="circle"),
                opacity=0.95,
                hovertemplate="<b>%{y:$,.0f}</b><extra>" + hist_label + "</extra>",
            )
        )

    # Higher-visibility dashed lines for non-best candidate models
    palette = px.colors.qualitative.Dark2 + px.colors.qualitative.Bold
    other_models = [m for m in pred_df["model"].unique() if m != best_model]

    for idx, model_name in enumerate(other_models):
        sub = pred_df[pred_df["model"] == model_name]
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=sub["quarter"],
                y=sub["predicted_value"],
                mode="lines+markers",
                name=model_name,
                line=dict(color=color, width=2.4, dash="dash"),
                marker=dict(size=7, color=color),
                opacity=0.78,
                hovertemplate="%{y:$,.0f}<extra>" + model_name + "</extra>",
            )
        )

    # Highlight the best model on top
    if best_model is not None and best_model in pred_df["model"].values:
        best_sub = pred_df[pred_df["model"] == best_model]
        best_label = f"★ {best_model} (Best Model)"
        fig.add_trace(
            go.Scatter(
                x=best_sub["quarter"],
                y=best_sub["predicted_value"],
                mode="lines+markers",
                name=best_label,
                line=dict(color="#2563eb", width=4.5, dash="solid"),
                marker=dict(
                    size=11,
                    color="#1d4ed8",
                    symbol="diamond",
                    line=dict(width=1.5, color="white"),
                ),
                opacity=1.0,
                hovertemplate="<b>%{y:$,.0f}</b><extra>" + best_label + "</extra>",
            )
        )

    # Vertical divider separating historical actuals from forecast horizon
    if not hist_df.empty and not pred_df.empty and forecast_start_quarter in ordered_quarters:
        boundary_idx = ordered_quarters.index(forecast_start_quarter) - 0.5
        fig.add_vline(
            x=boundary_idx,
            line_width=1.5,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="Forecast Start",
            annotation_position="top right",
            annotation_font_color="#475569",
        )

    fig.update_layout(
        title=f"{var_label} — Historical & Forecasted Trajectory ({city_label})",
        template="plotly_white",
        xaxis=dict(
            title="Quarter",
            type="category",
            categoryorder="array",
            categoryarray=ordered_quarters,
        ),
        yaxis=dict(
            title=y_axis_title,
            tickprefix="$",
            tickformat=",.0f",
        ),
        hovermode="x unified",
        legend_title_text="Series / Forecasting Models",
        margin=dict(l=50, r=20, t=60, b=40),
    )
    return fig


def build_metrics_table_data(region_id: int, dependent_variable: str) -> tuple[list[dict], list[dict]]:
    df = repo.get_metrics(region_id, dependent_variable)
    best_model = repo.get_best_model(region_id, dependent_variable)

    columns = [
        {"name": "model", "label": "Model", "field": "model", "align": "left", "sortable": True},
        {"name": "rmse", "label": "RMSE", "field": "rmse", "align": "right", "sortable": True},
        {"name": "mae", "label": "MAE", "field": "mae", "align": "right", "sortable": True},
        {"name": "msle", "label": "MSLE", "field": "msle", "align": "right", "sortable": True},
        {"name": "smape", "label": "sMAPE (%)", "field": "smape", "align": "right", "sortable": True},
        {"name": "mase", "label": "MASE", "field": "mase", "align": "right", "sortable": True},
    ]

    if df.empty:
        return columns, []

    formatted = df.copy()
    formatted["model"] = formatted["model"].apply(
        lambda m: f"★ {m} (Best)" if best_model is not None and m == best_model else m
    )
    formatted["rmse"] = formatted["rmse"].round(2)
    formatted["mae"] = formatted["mae"].round(2)
    formatted["msle"] = formatted["msle"].round(7)
    formatted["smape"] = formatted["smape"].round(4)
    formatted["mase"] = formatted["mase"].round(4)

    return columns, formatted.to_dict(orient="records")


def build_best_model_predictors_table(
    region_id: int,
    dependent_variable: str,
    best_model: str | None,
) -> tuple[str, list[dict], list[dict]] | None:
    """Return (section_title, columns, rows) if best_model uses Regression, DFM, NNETAR, or VAR."""
    if not best_model:
        return None

    model_lower = best_model.lower()

    if "regression" in model_lower:
        columns = [
            {"name": "coefficient", "label": "Coefficient", "field": "coefficient", "align": "left", "sortable": True},
            {"name": "coefficient_value", "label": "Coefficient Value", "field": "coefficient_value", "align": "right", "sortable": True},
            {"name": "std_error", "label": "Standard Error", "field": "std_error", "align": "right", "sortable": True},
            {"name": "lags", "label": "Lagged/Shifted Back By", "field": "lags", "align": "right", "sortable": True},
            {"name": "transformation", "label": "Transformation", "field": "transformation", "align": "left", "sortable": True},
        ]
        rows = repo.get_xreg_coefficients(region_id, dependent_variable, best_model)
        return f"Best Model Predictors — {best_model}", columns, rows

    if "dfm" in model_lower or "nnetar" in model_lower:
        columns = [
            {"name": "variable", "label": "Variable", "field": "variable", "align": "left", "sortable": True},
            {"name": "pc", "label": "Principal Component", "field": "pc", "align": "left", "sortable": True},
            {"name": "loading", "label": "Loading", "field": "loading", "align": "right", "sortable": True},
            {"name": "lag", "label": "Lagged/Shifted Back By", "field": "lag", "align": "right", "sortable": True},
            {"name": "transformation", "label": "Transformation", "field": "transformation", "align": "left", "sortable": True},
        ]
        rows = repo.get_important_pc_loadings(region_id, dependent_variable, best_model)
        return f"Best Model Principal Component Loadings — {best_model}", columns, rows

    # Checked last because DFM model strings also contain "VAR" (e.g., "DFM - 6 PCs, VAR(5)")
    if "var" in model_lower:
        columns = [
            {"name": "variable", "label": "Variable", "field": "variable", "align": "left", "sortable": True},
            {"name": "lag", "label": "Lagged/Shifted Back By", "field": "lag", "align": "right", "sortable": True},
            {"name": "transformation", "label": "Transformation", "field": "transformation", "align": "left", "sortable": True},
        ]
        rows = repo.get_var_variables(region_id, dependent_variable, best_model)
        return f"Best Model Predictors — {best_model}", columns, rows

    return None


def build_model_type_counts_figure(dependent_variable: str) -> go.Figure:
    """Horizontal descending bar chart of winning model counts by model family."""
    var_label = VARIABLE_OPTIONS.get(dependent_variable, dependent_variable)
    df = repo.get_best_model_type_counts(dependent_variable)

    if df.empty or int(df["count"].sum()) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="No Best Model Data Available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color="#64748b"),
        )
        fig.update_layout(
            title=f"Best Model Counts by Model Type — {var_label}",
            template="plotly_white",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    max_count = int(df["count"].max())
    fig = go.Figure(
        go.Bar(
            x=df["count"],
            y=df["model_type"],
            orientation="h",
            text=df["count"],
            textposition="outside",
            cliponaxis=False,
            marker=dict(color="#2563eb"),
            hovertemplate="<b>%{y}</b><br>Best Model Count: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Best Model Counts by Model Type — {var_label} ({int(df['count'].sum())} Metros)",
        template="plotly_white",
        xaxis=dict(
            title="Number of Metros Selected as Best Model",
            range=[0, max(1, max_count * 1.15)],
            tickformat=",d",
        ),
        yaxis=dict(
            title="Model Type",
            autorange="reversed",
            automargin=True,
        ),
        margin=dict(l=220, r=40, t=60, b=50),
        height=380,
    )
    return fig


def build_variable_usage_figure(
    dependent_variable: str,
    mode: str = "all",
) -> tuple[go.Figure, int, list[tuple[str, list[str]]]]:
    """Horizontal descending bar chart of predictor appearances (All vs. Consolidated Predictors)."""
    var_label = VARIABLE_OPTIONS.get(dependent_variable, dependent_variable)
    mode_label = PREDICTOR_USAGE_MODES.get(mode, "All Predictors")
    is_consolidated = mode == "consolidated"

    if is_consolidated:
        df, multi_category_matches = repo.get_consolidated_best_model_variable_usage(
            dependent_variable
        )
    else:
        df = repo.get_best_model_variable_usage(dependent_variable)
        multi_category_matches = []

    if df.empty:
        empty_title, _ = format_wrapped_plotly_title(
            f"Predictor Appearances in Best Models ({mode_label})",
            var_label,
        )
        fig = go.Figure()
        fig.add_annotation(
            text="No Predictor Usage Data Available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color="#64748b"),
        )
        fig.update_layout(
            title=dict(
                text=empty_title,
                xref="container",
                x=0.02,
                xanchor="left",
                y=1.0,
                yanchor="top",
                pad=dict(t=24, b=12),
            ),
            template="plotly_white",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=40, r=40, t=120, b=40),
            height=360,
        )
        return fig, 360, multi_category_matches

    max_count = int(df["count"].max())
    custom_breakdown = list(zip(df["pc_count"], df["var_count"], df["xreg_count"]))
    bar_color = "#1d4ed8" if is_consolidated else "#0f766e"
    count_summary = (
        f"{len(df)} Categories / Individual Predictors, {int(df['count'].sum())} Total Category Appearances"
        if is_consolidated
        else f"{len(df)} Unique Predictors, {int(df['count'].sum())} Total Appearances"
    )

    wrapped_title, title_line_count = format_wrapped_plotly_title(
        main_title=f"Predictor Appearances in Best Models ({mode_label})",
        subtitle=f"{var_label} — {count_summary}",
        max_line_chars=72,
    )
    top_margin = 135 + title_line_count * 26
    chart_height = max(560, len(df) * 26 + top_margin + 45)

    fig = go.Figure(
        go.Bar(
            x=df["count"],
            y=df["variable"],
            orientation="h",
            text=df["count"],
            textposition="outside",
            cliponaxis=False,
            customdata=custom_breakdown,
            marker=dict(color=bar_color),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Total Appearances: %{x}<br>"
                "PC Loadings (DFM/NNETAR): %{customdata[0]} | "
                "VAR: %{customdata[1]} | "
                "XREG ARIMA: %{customdata[2]}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=dict(
            text=wrapped_title,
            xref="container",
            x=0.02,
            xanchor="left",
            y=1.0,
            yanchor="top",
            pad=dict(t=24, b=16),
        ),
        template="plotly_white",
        xaxis=dict(
            title=dict(
                text="Total Appearances in Best Models (PCs + VAR + XREG ARIMA)",
                standoff=14,
            ),
            range=[0, max(1, max_count * 1.12)],
            tickformat=",d",
            side="top",
        ),
        yaxis=dict(
            title="Predictor Group / Variable" if is_consolidated else "Predictor Variable",
            autorange="reversed",
            automargin=True,
            tickfont=dict(size=11),
        ),
        margin=dict(l=320, r=45, t=top_margin, b=40),
        height=chart_height,
    )
    return fig, chart_height, multi_category_matches

def render_purpose_content() -> None:
    """Render the shared Purpose section content for both Welcome and Methodology/Insights."""
    top_bullets: list[tuple[str, list[str]]] = [
        (
            "Instead of covering a single home price, forecasts now cover four core housing segments: "
            "condo/co-op home prices, single-family home prices, single-family monthly rent, "
            "and multi-family monthly rent.",
            [
                "This broadens the tool's usefulness across all life stages, accommodating different priorities and household "
                "structures ranging from single individuals (such as myself) to roommates to "
                "married families with dependents.",
                "Based on forecasts across the four major home/rental options and user-specified monthly budget parameters, the "
                "minimum pre-tax income needed to sustain a desired lifestyle after relocating can be estimated, giving job "
                "seekers and prospective movers a concrete income benchmark for salary negotiations "
                "and targeted job searches.",
            ],
        ),
        (
            "Enables users to conduct their own cost-benefit analysis by comparing a side-by-side "
            "snapshot of forecasted housing or rental costs alongside key quality-of-life metrics "
            "across four different cities.",
            [],
        ),
        (
            "Allows users to compare historical and forecasted housing prices across metropolitan "
            "areas alongside important quality-of-life metrics—including the Implicit Regional Price "
            "Deflator (IRPD), a Bureau of Economic Analysis index derived from Regional Price Parities "
            "and U.S. Personal Consumption Expenditures to compare regional price levels over time.",
            [],
        ),
        (
            "Helps users identify which predictor variables contributed most to the best-performing "
            "forecasting model for applicable cities.",
            [],
        ),
    ]

    with ui.column().classes("w-full gap-3 text-sm text-slate-600 leading-relaxed"):
        ui.label(
            "As a young professional currently renting and working in the Washington, D.C. "
            "metropolitan area, I know for certain that D.C. will not be my 'forever home.' "
            "Although I am privileged to have an excellent work environment and access to "
            "countless remarkable places—such as Shenandoah National Park, the "
            "National Mall, and Old Town Alexandria—I have an innate desire for new, interesting experiences that shall be "
            "realized within the next decade."
        )
        ui.label(
            "I was born and raised in Virginia, attended the University of Virginia, and currently "
            "live and work on the Virginia side of the Washington, D.C. area. Virginia truly is a "
            "great state with excellent economic opportunities and an ideal location, and I have "
            "loved calling it home (and still do!). Even so, after so many incredible experiences over the past "
            "decade—from road trips and vacations to one-off trips to Boston, Miami, Salt Lake City, "
            "Los Angeles, Rapid City, and many other cities—I know I need something new and that a "
            "change of pace is the right call for the long term. To that end, my initial purpose for "
            "this project was to forecast housing prices across metropolitan areas nationwide as a "
            "way to learn more about different U.S. cities, evaluating at least one city from every state."
        )
        ui.label(
            "While my initial purpose was certainly accomplished, I discovered several additional "
            "uses and features for this project during development, which include:"
        )

        with ui.column().classes("w-full gap-2 pl-2"):
            for bullet_text, sub_bullets in top_bullets:
                with ui.column().classes("w-full gap-1.5"):
                    with ui.row().classes("w-full items-start gap-2 no-wrap"):
                        ui.label("•").classes("font-bold text-slate-700 select-none")
                        ui.label(bullet_text).classes("flex-1")

                    if sub_bullets:
                        with ui.column().classes("w-full gap-1 pl-6"):
                            for sub_text in sub_bullets:
                                with ui.row().classes("w-full items-start gap-2 no-wrap"):
                                    ui.label("◦").classes("font-semibold text-slate-500 select-none")
                                    ui.label(sub_text).classes("flex-1")


def render_welcome_tab(
    tabs_control: ui.tabs,
    tab_targets: dict[str, ui.tab],
) -> None:
    """Renders the Welcome tab with templated Purpose, clickable User Guide + Navigation, and Source Code."""
    subsequent_tabs: list[tuple[str, list[str], list[tuple[str, str, list[str]]]]] = [
        (
            "Home/Rental Forecasts",
            [
                (
                    "This section displays the forecasts from all models for the current Primary Metro area "
                    "selected in the sidebar. The forecasts from the model with the best train/test performance "
                    "is highlighted and starred alongside the forecasts from all the other models. Each model "
                    "was initially trained on dependent variable data leading up to 2025 Q3 and evaluated on the relevant test set "
                    "using home price/rental values from 2025 Q4 to 2026 Q3."
                ),
                (
                    "The five performance metrics used to evaluate each model are:\n"
                    "1. Root Mean Square Error (RMSE)\n"
                    "2. Mean Absolute Error (MAE)\n"
                    "3. Mean Squared Logarithmic Error (MSLE)\n"
                    "4. Symmetric Mean Absolute Percentage Error (sMAPE)\n"
                    "5. Mean Absolute Scaled Error (MASE)"
                ),
                (
                    "The best model for a given home/rental price and city was determined using the following "
                    "process: if a model has the best performance for at least 3 metrics, then it is considered "
                    "the best by default. Otherwise, the model with the lowest sMAPE value "
                    "is chosen as the best. This is because sMAPE is harsher toward under-forecasts, which "
                    "would otherwise lead to lower income estimates when analyzing affordability (overestimating "
                    "is preferred to underestimating)."
                ),
                (
                    "Additionally, if the best model was based directly on predictors (such as Regression with "
                    "ARIMA errors and Vector Auto Regression), those variables are displayed alongside their "
                    "associated lag and transformation type. Some datasets ended in 2024, so some variables "
                    "were lagged/shifted back by 10 or more quarters to be used alongside more recent data from "
                    "2026. Most variables were first-differenced if they were originally determined to be not "
                    "stationary based on the KPSS Unit Root test, although the growth rate transformation was "
                    "used for Real GDP."
                ),
                (
                    "If the best model was trained on principal components (such as the Dynamic Factor Model "
                    "and Neural Network Autoregressive Model), the three variables with the largest "
                    "contribution (absolute loading) for each of the included principal components are shown with their "
                    "loading values, number of quarters shifted back by, and any transformations applied."
                ),
            ],
            [],
        ),
        (
            "Compare Metros",
            [
                (
                    "This section allows you to compare the Primary Metro area selected in the sidebar "
                    "side by side with up to three additional Comparison Metros across two views:"
                ),
            ],
            [
                (
                    "Quality of Life Comparison",
                    "quality_of_life",
                    [
                        (
                            "Displays four side-by-side 5-spoke spider plots (one for the Primary Metro and "
                            "three selectable Comparison Metros) alongside a summary comparison table for a "
                            "selected forecast quarter (2026 Q4 through 2027 Q3). Each spoke is scaled to "
                            "the all-metro minimum–maximum range (where lower values are better) across "
                            "Forecasted Home/Rental Price, Total Crime per 100,000, Regional Price Parities "
                            "(All Items), Annual Delay Hours per Auto Commuter, and Unemployment Rate Average. "
                        ),
                    ],
                ),
                (
                    "Historical Comparison",
                    "historical",
                    [
                        (
                            "Displays an interactive multi-metro line chart and expandable historical data "
                            "tables comparing the Primary Metro and up to three Comparison Metros over time. "
                            "You can switch between Historical & Forecasted Home/Rental Prices, Total "
                            "Population, Total Crime per 100,000, Implicit Regional Price Deflator (IRPD), "
                            "Regional Price Parities (All Items), Annual Delay Hours per Auto Commuter, and "
                            "Quarterly Unemployment Rate Average."
                        ),
                    ],
                ),
            ],
        ),
        (
            "Lifestyle Affordability",
            [
                """This section displays the estimated minimum pre-tax income needed to sustain the desired lifestyle based on the Fixed Costs, Roth Retirement / Savings Contributions, and Everything Else values entered in the sidebar.
                """
            ],
            [],
        ),
        (
            "Model Analysis",
            [
                (
                    "This section displays how many times each model type achieved the best performance across "
                    "all 62 cities for the home price or rental type currently selected in the sidebar."
                ),
                (
                    "It also tracks how frequently each predictor variable appeared in those winning models, "
                    "where higher counts indicate greater usefulness across different metropolitan areas. You "
                    "can view these predictors individually or grouped into broad thematic categories—such as "
                    "Personal Consumption Expenditures, Housing / Rental factors, Electricity Sales and Prices, "
                    "Employment and Wages, Traffic, and Regional Price Parities."
                ),
            ],
            [],
        ),
        (
            "Methodology/Insights",
            [
                "This section contains the methodology and for this project, which contains a rehashing of the earlier motivation/purpose, data collected, models used, and key/interesting takeaways."
            ],
            [],
        ),
        (
            "Citations",
            [
                "This section contains the links to all of the data and information sources used in this project."
            ],
            [],
        ),
    ]

    welcome_group = ExpansionGroupController()

    with ui.column().classes("w-full gap-4"):
        with ui.card().classes("w-full bg-slate-50 border border-slate-200 shadow-none p-6"):
            ui.label("Welcome to the U.S. Metro Housing Forecast & Affordability Dashboard").classes(
                "text-2xl font-bold text-slate-900 mb-1"
            )
            ui.label(
                "Developed by Evan Smith as a final project deliverable for the Harvard Extension School course CSCI E-116 (Fall 2026)."
            ).classes("text-sm text-slate-600")

        with ui.row().classes("w-full justify-end"):
            welcome_group.make_button()

        with ui.card().classes("w-full p-2"):
            with welcome_group.add("Purpose", value=True):
                with ui.column().classes("w-full px-4 pb-4 pt-1"):
                    ui.separator().classes("mb-3")
                    render_purpose_content()

        with ui.card().classes("w-full p-2"):
            with welcome_group.add("User Guide + Navigation", value=True):
                with ui.column().classes("w-full px-4 pb-4 pt-1"):
                    ui.separator().classes("mb-3")
                    ui.label(
                        "This dashboard contains a lot of information to explore and understand. This section is designed to provide a high-level overview on the purpose of each section and the features it has to offer."
                    ).classes("text-sm text-slate-600 mb-4")

                    with ui.column().classes("w-full gap-4"):
                        for tab_title, paragraphs, subsections in subsequent_tabs:
                            target_tab = tab_targets[tab_title]
                            with ui.column().classes("w-full gap-1 pl-3 border-l-2 border-blue-600"):
                                with ui.row().classes(
                                    "items-center gap-1 cursor-pointer group w-fit"
                                ).on("click", lambda t=target_tab: tabs_control.set_value(t)):
                                    ui.label(tab_title).classes(
                                        "text-base font-semibold text-blue-700 "
                                        "group-hover:text-blue-900 group-hover:underline"
                                    )
                                    ui.icon("arrow_forward", size="16px").classes(
                                        "text-blue-700 group-hover:text-blue-900"
                                    )

                                with ui.column().classes("w-full gap-2.5 mt-1"):
                                    for paragraph in paragraphs:
                                        ui.label(paragraph).classes(
                                            "text-sm text-slate-600 leading-relaxed whitespace-pre-line"
                                        )

                                if subsections:
                                    with ui.column().classes("w-full gap-3 mt-2 pl-4"):
                                        for sub_title, sub_mode_key, sub_paragraphs in subsections:
                                            def on_subsection_click(
                                                m: str = sub_mode_key,
                                                t: ui.tab = target_tab,
                                            ) -> None:
                                                state.compare_view_mode = m
                                                render_compare_metros.refresh()
                                                tabs_control.set_value(t)

                                            with ui.column().classes(
                                                "w-full gap-1 pl-3 border-l-2 border-blue-300"
                                            ):
                                                with ui.row().classes(
                                                    "items-center gap-1 cursor-pointer group w-fit"
                                                ).on("click", on_subsection_click):
                                                    ui.label(sub_title).classes(
                                                        "text-sm font-semibold text-blue-700 "
                                                        "group-hover:text-blue-900 group-hover:underline"
                                                    )
                                                    ui.icon("arrow_forward", size="14px").classes(
                                                        "text-blue-700 group-hover:text-blue-900"
                                                    )

                                                with ui.column().classes("w-full gap-2 mt-0.5"):
                                                    for sub_paragraph in sub_paragraphs:
                                                        ui.label(sub_paragraph).classes(
                                                            "text-sm text-slate-600 leading-relaxed whitespace-pre-line"
                                                        )

        with ui.card().classes("w-full p-2"):
            with welcome_group.add("Source Code", value=True):
                with ui.column().classes("w-full px-4 pb-4 pt-1"):
                    ui.separator().classes("mb-3")
                    with ui.row().classes("items-center gap-1 flex-wrap"):
                        ui.label("The source code repository for this dashboard is located here:").classes(
                            "text-sm text-slate-600 leading-relaxed"
                        )
                        ui.link(
                            "https://github.com/esmith8/csci116-final-project",
                            "https://github.com/esmith8/csci116-final-project",
                            new_tab=True,
                        ).classes("text-sm text-blue-700 hover:text-blue-900 underline break-all")

forecast_plot: ui.plotly | None = None


def update_forecast_plot_only() -> None:
    """Update only the existing Plotly figure without recreating the DOM or tables."""
    global forecast_plot
    if forecast_plot is None:
        return
    clamp_historical_quarters()
    new_fig = build_predictions_figure(
        state.region_id,
        state.dependent_variable,
        state.historical_quarters,
    )
    forecast_plot.update_figure(new_fig)


@ui.refreshable
def render_visualization_controls() -> None:
    """Renders the non-NA-bounded historical window slider (dependent variable is in the sidebar)."""
    max_quarters = clamp_historical_quarters()

    with ui.card().classes("w-full bg-slate-50 border border-slate-200 shadow-none p-4 pb-6"):
        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full justify-between items-center"):
                ui.label("Historical Observation Window").classes(
                    "text-sm font-semibold text-slate-700"
                )
                history_readout = ui.label(
                    format_history_readout(state.historical_quarters, max_quarters)
                ).classes("text-xs font-medium text-blue-700")

            def on_history_preview(e) -> None:
                # Lightweight readout update while dragging (no DB or Plotly work)
                if e.value is not None:
                    state.historical_quarters = int(e.value)
                    history_readout.set_text(
                        format_history_readout(state.historical_quarters, max_quarters)
                    )

            def on_history_commit(e) -> None:
                # Re-query and redraw only once the user releases the slider
                new_val = e.args if isinstance(e.args, (int, float)) else slider.value
                if new_val is not None:
                    state.historical_quarters = int(new_val)
                    history_readout.set_text(
                        format_history_readout(state.historical_quarters, max_quarters)
                    )
                    update_forecast_plot_only()

            slider = (
                ui.slider(
                    min=0,
                    max=max_quarters,
                    step=1,
                    value=state.historical_quarters,
                    on_change=on_history_preview,
                )
                .on("update:model-value", on_history_commit, throttle=0.25, leading_events=False)
                .props("label-always switch-label-side")
                .classes("w-full mt-1 mb-4")
            )

            if max_quarters == 0:
                slider.disable()


@ui.refreshable
def render_visualization_body() -> None:
    """Re-renders the forecast plot, performance metrics, and predictor table."""
    global forecast_plot
    clamp_historical_quarters()
    var_label = VARIABLE_OPTIONS.get(state.dependent_variable, state.dependent_variable)
    best_model = repo.get_best_model(state.region_id, state.dependent_variable)

    with ui.column().classes("w-full gap-4"):
        with ui.card().classes("w-full p-4"):
            fig = build_predictions_figure(
                state.region_id,
                state.dependent_variable,
                state.historical_quarters,
            )
            forecast_plot = ui.plotly(fig).classes("w-full h-[460px]")

        # Performance metrics table below the plot
        with ui.card().classes("w-full p-4"):
            ui.label(f"Model Performance Metrics — {var_label}").classes(
                "text-base font-semibold text-slate-800 mb-2"
            )
            columns, rows = build_metrics_table_data(state.region_id, state.dependent_variable)
            if rows:
                ui.table(
                    columns=columns,
                    rows=rows,
                    row_key="model",
                    pagination=10,
                ).classes("w-full")
            else:
                ui.label("No performance metrics available for this series.").classes(
                    "text-sm text-slate-500 italic"
                )

        # Conditional Best Model Predictors / Variables section (Regression, DFM, NNETAR, or VAR only)
        predictor_section = build_best_model_predictors_table(
            state.region_id,
            state.dependent_variable,
            best_model,
        )
        if predictor_section is not None:
            section_title, pred_cols, pred_rows = predictor_section
            with ui.card().classes("w-full p-4"):
                ui.label(section_title).classes(
                    "text-base font-semibold text-slate-800 mb-2"
                )
                if pred_rows:
                    ui.table(
                        columns=pred_cols,
                        rows=pred_rows,
                        row_key="_row_id",
                        pagination=15,
                    ).classes("w-full")
                else:
                    ui.label("No predictor records found for the selected best model.").classes(
                        "text-sm text-slate-500 italic"
                    )


@ui.refreshable
def render_compare_metros() -> None:
    """Renders the Compare Metros tab with Quality of Life Comparison (default) and Historical Comparison views."""
    var_label = VARIABLE_OPTIONS.get(state.dependent_variable, state.dependent_variable)
    quarters = FORECAST_QUARTERS or ["2026 Q4", "2027 Q1", "2027 Q2", "2027 Q3"]
    if state.selected_forecast_quarter not in quarters:
        state.selected_forecast_quarter = quarters[0]
    if state.compare_view_mode not in COMPARE_VIEW_MODES:
        state.compare_view_mode = "quality_of_life"
    if state.compare_radial_direction not in {"outer_best", "center_best"}:
        state.compare_radial_direction = "outer_best"
    if state.compare_scale_mode not in {"absolute", "percentile"}:
        state.compare_scale_mode = "absolute"

    slot_region_ids = [state.region_id] + list(state.compare_region_ids)
    is_qol_view = state.compare_view_mode == "quality_of_life"

    def set_radial_direction(direction: str) -> None:
        state.compare_radial_direction = direction
        render_compare_metros.refresh()

    def set_scale_mode(mode: str) -> None:
        state.compare_scale_mode = mode
        render_compare_metros.refresh()

    with ui.column().classes("w-full gap-4"):
        # Overall Section Title, Controls Grid, & View Mode Toggle Card
        with ui.card().classes("w-full bg-slate-50 border border-slate-200 shadow-none p-5"):
            with ui.row().classes("w-full justify-between items-start flex-wrap gap-4"):
                ui.label(
                    "Quality of Life Comparison"
                    if is_qol_view
                    else "Historical Comparison"
                ).classes("text-xl font-bold text-slate-900")

                with ui.row().classes("items-center gap-2 flex-wrap"):
                    for mode_key, mode_label in COMPARE_VIEW_MODES.items():
                        is_active = state.compare_view_mode == mode_key

                        def on_view_mode_click(m: str = mode_key) -> None:
                            state.compare_view_mode = m
                            render_compare_metros.refresh()

                        btn = ui.button(mode_label, on_click=on_view_mode_click).props("no-caps")
                        if is_active:
                            btn.props("color=primary").classes("px-4 py-1.5 font-semibold")
                        else:
                            btn.props("outline color=primary").classes("px-4 py-1.5 bg-white")

            if is_qol_view:
                with ui.row().classes("w-full items-start flex-wrap gap-x-12 gap-y-4 mt-3"):
                    # Left: 2x3 Grid (Headers + Radial Direction & Scale Buttons)
                    with ui.element("div").classes(
                        "grid grid-cols-2 gap-x-4 gap-y-2 items-center"
                    ):
                        # Row 1: Headers
                        radial_direction_label = (
                            "Higher = Better"
                            if state.compare_radial_direction != "center_best"
                            else "Lower = Better"
                        )
                        ui.label(f"Radial Direction ({radial_direction_label})").classes(
                            "text-xs font-bold uppercase tracking-wide text-slate-700"
                        )
                        ui.label("Scale").classes(
                            "text-xs font-bold uppercase tracking-wide text-slate-700"
                        )

                        # Row 2: Outer = Best | Absolute (Min-Max)
                        outer_btn = ui.button(
                            "Outer = Best (Larger Area)",
                            on_click=lambda: set_radial_direction("outer_best"),
                        ).props("no-caps dense")
                        if state.compare_radial_direction == "outer_best":
                            outer_btn.props("color=primary").classes("w-full px-3 py-1 font-semibold")
                        else:
                            outer_btn.props("outline color=primary").classes("w-full px-3 py-1 bg-white")

                        abs_btn = ui.button(
                            "Absolute (Min-Max)",
                            on_click=lambda: set_scale_mode("absolute"),
                        ).props("no-caps dense")
                        if state.compare_scale_mode == "absolute":
                            abs_btn.props("color=primary").classes("w-full px-3 py-1 font-semibold")
                        else:
                            abs_btn.props("outline color=primary").classes("w-full px-3 py-1 bg-white")

                        # Row 3: Center = Best | Percentile (Relative)
                        center_btn = ui.button(
                            "Center = Best (Smaller Area)",
                            on_click=lambda: set_radial_direction("center_best"),
                        ).props("no-caps dense")
                        if state.compare_radial_direction == "center_best":
                            center_btn.props("color=primary").classes("w-full px-3 py-1 font-semibold")
                        else:
                            center_btn.props("outline color=primary").classes("w-full px-3 py-1 bg-white")

                        pct_btn = ui.button(
                            "Percentile (Relative)",
                            on_click=lambda: set_scale_mode("percentile"),
                        ).props("no-caps dense")
                        if state.compare_scale_mode == "percentile":
                            pct_btn.props("color=primary").classes("w-full px-3 py-1 font-semibold")
                        else:
                            pct_btn.props("outline color=primary").classes("w-full px-3 py-1 bg-white")

                    # Right: Forecast Date Selection Option (separated by horizontal whitespace)
                    with ui.column().classes("gap-2"):
                        ui.label("Forecast Date").classes(
                            "text-xs font-bold uppercase tracking-wide text-slate-700"
                        )
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            for q_label in quarters[:4]:
                                is_active = q_label == state.selected_forecast_quarter

                                def on_quarter_click(q: str = q_label) -> None:
                                    state.selected_forecast_quarter = q
                                    render_compare_metros.refresh()

                                btn = ui.button(q_label, on_click=on_quarter_click).props("no-caps dense")
                                if is_active:
                                    btn.props("color=primary").classes("px-4 py-1 font-semibold")
                                else:
                                    btn.props("outline color=primary").classes("px-4 py-1 bg-white")

                        ui.label(
                            f"Active Forecast Series: {var_label} ({state.selected_forecast_quarter})"
                        ).classes("text-xs text-slate-600 mt-0.5")
            else:
                ui.label(
                    "Historical & forecasted trajectories across selected metropolitan areas"
                ).classes("text-lg italic text-slate-600 mt-1")

        if is_qol_view:
            slot_summaries: list[tuple[str, int, dict]] = []

            # Four Side-by-Side Spider Plot Cards
            with ui.element("div").classes(
                "w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 items-stretch"
            ):
                for idx, rid in enumerate(slot_region_ids):
                    line_color, fill_color = SPIDER_PALETTE[idx % len(SPIDER_PALETTE)]
                    city_base_label = CITY_OPTIONS.get(rid, f"Region {rid}")
                    display_title = (
                        f"{city_base_label} (Primary)" if idx == 0 else city_base_label
                    )

                    fig, summary = build_metro_spider_figure(
                        region_id=rid,
                        dependent_variable=state.dependent_variable,
                        forecast_quarter=state.selected_forecast_quarter,
                        line_color=line_color,
                        fill_color=fill_color,
                        scale_mode=state.compare_scale_mode,
                        radial_direction=state.compare_radial_direction,
                    )
                    slot_summaries.append((display_title, rid, summary))

                    card_border = (
                        "border-2 border-blue-600" if idx == 0 else "border border-slate-200"
                    )
                    with ui.card().classes(
                        f"w-full h-full p-3 flex flex-col justify-start {card_border}"
                    ):
                        with ui.column().classes("w-full h-[64px] shrink-0 justify-center gap-1"):
                            if idx == 0:
                                ui.label(display_title).classes(
                                    "text-base font-bold text-blue-800 leading-tight"
                                )
                                ui.label("Primary Metro Area (from sidebar)").classes(
                                    "text-xs text-slate-500"
                                )
                            else:
                                comp_idx = idx - 1

                                def on_compare_city_change(e, c_idx: int = comp_idx) -> None:
                                    if e.value is not None:
                                        state.compare_region_ids[c_idx] = int(e.value)
                                        render_compare_metros.refresh()

                                ui.select(
                                    options=CITY_OPTIONS,
                                    value=rid,
                                    label=f"Comparison Metro {idx}",
                                    with_input=True,
                                    on_change=on_compare_city_change,
                                ).classes("w-full")

                        ui.plotly(fig).classes("w-full h-[340px] shrink-0")

                        if summary["missing_variables"]:
                            with ui.card().classes(
                                "w-full bg-amber-50 border border-amber-200 shadow-none px-3 py-2 mt-2"
                            ):
                                ui.label(
                                    "NA / Insufficient Data: "
                                    + ", ".join(summary["missing_variables"])
                                ).classes("text-xs text-amber-900 leading-snug")

            # Side-by-Side Comparison Summary Table (includes Rank or Percentile in parentheses)
            standing_label = (
                "All-Metro Percentile"
                if state.compare_scale_mode == "percentile"
                else "All-Metro Rank"
            )
            with ui.card().classes("w-full p-4"):
                ui.label(
                    f"Side-by-Side Metro Comparison Values ({standing_label} in Parentheses) & All-Metro Ranges"
                ).classes("text-base font-semibold text-slate-800 mb-2")
                comp_columns = [
                    {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                    {"name": "all_range", "label": "All-Metro Min–Max Range", "field": "all_range", "align": "right"},
                ]
                for idx, (title, _, _) in enumerate(slot_summaries):
                    comp_columns.append(
                        {
                            "name": f"metro_{idx}",
                            "label": title,
                            "field": f"metro_{idx}",
                            "align": "right",
                        }
                    )

                ref_sum = slot_summaries[0][2]
                comp_rows = [
                    {
                        "_row_id": "forecast_price",
                        "metric": f"Forecasted {var_label} ({state.selected_forecast_quarter})",
                        "all_range": ref_sum["price_range_fmt"],
                        **{f"metro_{i}": s[2]["price_table_fmt"] for i, s in enumerate(slot_summaries)},
                    },
                    {
                        "_row_id": "crime_rate",
                        "metric": f"Total Crime per 100,000 ({ref_sum['crime_year']})",
                        "all_range": ref_sum["crime_range_fmt"],
                        **{f"metro_{i}": s[2]["crime_table_fmt"] for i, s in enumerate(slot_summaries)},
                    },
                    {
                        "_row_id": "rpp",
                        "metric": f"Regional Price Parities: All Items ({ref_sum['rpp_year']})",
                        "all_range": ref_sum["rpp_range_fmt"],
                        **{f"metro_{i}": s[2]["rpp_table_fmt"] for i, s in enumerate(slot_summaries)},
                    },
                    {
                        "_row_id": "delay_hours",
                        "metric": f"Annual Delay Hours / Auto Commuter ({ref_sum['delay_year']})",
                        "all_range": ref_sum["delay_range_fmt"],
                        **{f"metro_{i}": s[2]["delay_table_fmt"] for i, s in enumerate(slot_summaries)},
                    },
                    {
                        "_row_id": "unemployment",
                        "metric": f"Unemployment Rate Average ({ref_sum['unemp_quarter']})",
                        "all_range": ref_sum["unemp_range_fmt"],
                        **{f"metro_{i}": s[2]["unemp_table_fmt"] for i, s in enumerate(slot_summaries)},
                    },
                ]
                ui.table(
                    columns=comp_columns,
                    rows=comp_rows,
                    row_key="_row_id",
                ).props("flat bordered hide-bottom").classes("w-full")

        else:
            # Selected Comparison Metros Selector Bar (synced with state.compare_region_ids)
            slot_titles: list[tuple[str, int]] = []
            with ui.card().classes("w-full bg-slate-50 border border-slate-200 shadow-none p-4"):
                with ui.element("div").classes(
                    "w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 items-center"
                ):
                    for idx, rid in enumerate(slot_region_ids):
                        city_base_label = CITY_OPTIONS.get(rid, f"Region {rid}")
                        display_title = (
                            f"{city_base_label} (Primary)" if idx == 0 else city_base_label
                        )
                        slot_titles.append((display_title, rid))

                        if idx == 0:
                            with ui.column().classes("gap-0.5"):
                                ui.label(display_title).classes(
                                    "text-sm font-bold text-blue-800 leading-tight"
                                )
                                ui.label("Primary Metro Area (from sidebar)").classes(
                                    "text-xs text-slate-500"
                                )
                        else:
                            comp_idx = idx - 1

                            def on_hist_compare_city_change(e, c_idx: int = comp_idx) -> None:
                                if e.value is not None:
                                    state.compare_region_ids[c_idx] = int(e.value)
                                    render_compare_metros.refresh()

                            ui.select(
                                options=CITY_OPTIONS,
                                value=rid,
                                label=f"Comparison Metro {idx}",
                                with_input=True,
                                on_change=on_hist_compare_city_change,
                            ).classes("w-full bg-white")

            # Historical & Forecast Trajectory Comparison Line Plot
            history_metric_options: dict[str, str] = {
                "price": f"Historical & Forecasted {var_label}",
                "population": "Total Population (Annual)",
                "crime": "Total Crime per 100,000 (Annual)",
                "irpd": "Implicit Regional Price Deflator (Annual)",
                "rpp": "Regional Price Parities: All Items (Annual)",
                "delay": "Annual Delay Hours / Auto Commuter (Annual)",
                "unemployment": "Unemployment Rate Average (Quarterly)",
                "bps_units_1_unit": "BPS Housing Units Authorized: 1 Unit (Quarterly)",
                "bps_units_5_units": "BPS Housing Units Authorized: 5 Units (Quarterly)",
            }
            if state.compare_history_metric not in history_metric_options:
                state.compare_history_metric = "price"

            with ui.card().classes("w-full p-4"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-4 mb-2"):
                    ui.label("Historical & Forecast Trajectory Comparison").classes(
                        "text-base font-semibold text-slate-800"
                    )

                    def on_history_metric_change(e) -> None:
                        if e.value is not None:
                            state.compare_history_metric = str(e.value)
                            render_compare_history_plot.refresh()

                    ui.select(
                        options=history_metric_options,
                        value=state.compare_history_metric,
                        label="Comparison Metric",
                        on_change=on_history_metric_change,
                    ).classes("w-96 bg-white")

                @ui.refreshable
                def render_compare_history_plot() -> None:
                    hist_fig = build_compare_history_figure(
                        slot_region_ids=slot_region_ids,
                        dependent_variable=state.dependent_variable,
                        metric_key=state.compare_history_metric,
                    )
                    ui.plotly(hist_fig).classes("w-full h-[430px]")

                    if state.compare_history_metric == "crime":
                        metros_data = COMPARE_DATASET.get("metros", {})
                        fallback_notes: list[str] = []
                        seen_rids: set[int] = set()

                        def _format_fb_clause(years: list[int], target_pop_yr: str) -> str:
                            yr_ranges = format_year_ranges(years)
                            if len(years) == 1:
                                return f"crime year {yr_ranges} uses the {target_pop_yr} population"
                            return f"crime years {yr_ranges} use the {target_pop_yr} population"

                        for idx, rid in enumerate(slot_region_ids):
                            if rid in seen_rids:
                                continue
                            seen_rids.add(rid)

                            m_info = metros_data.get(rid, {})
                            earliest_fb_years = m_info.get("crime_earliest_fallback_years", [])
                            latest_fb_years = m_info.get("crime_latest_fallback_years", [])
                            if not earliest_fb_years and not latest_fb_years:
                                continue

                            city_base_label = CITY_OPTIONS.get(rid, f"Region {rid}")
                            display_title = (
                                f"{city_base_label} (Primary)" if idx == 0 else city_base_label
                            )
                            earliest_yr = m_info.get("earliest_pop_year")
                            latest_yr = m_info.get("latest_pop_year")
                            earliest_str = str(earliest_yr) if earliest_yr is not None else "N/A"
                            latest_str = str(latest_yr) if latest_yr is not None else "N/A"
                            pop_span_str = (
                                earliest_str
                                if earliest_str == latest_str
                                else f"{earliest_str}–{latest_str}"
                            )

                            clauses: list[str] = []
                            if earliest_fb_years:
                                clauses.append(_format_fb_clause(earliest_fb_years, earliest_str))
                            if latest_fb_years:
                                clauses.append(_format_fb_clause(latest_fb_years, latest_str))

                            fallback_notes.append(
                                f"{display_title}: FRED population covers {pop_span_str} "
                                f"({'; '.join(clauses)})"
                            )

                        if fallback_notes:
                            with ui.card().classes(
                                "w-full bg-amber-50 border border-amber-200 shadow-none px-3 py-2 mt-2"
                            ):
                                ui.label(
                                    "Population Fallback Notice: For crime years without an exact FRED "
                                    "metro population match, years after the latest available population "
                                    "use the latest population, and all other unmatched years use the "
                                    "earliest available population:"
                                ).classes("text-xs font-semibold text-amber-900 mb-1")
                                for note in fallback_notes:
                                    ui.label(f"• {note}").classes(
                                        "text-xs text-amber-900 leading-snug ml-2"
                                    )

                render_compare_history_plot()

            # Annual & Quarterly Series Breakdown Tables for the Selected Metros
            with ui.expansion(
                "Annual & Quarterly Historical Series for Selected Metros",
                icon="table_chart",
                value=state.compare_history_expanded,
                on_value_change=lambda e: setattr(
                    state, "compare_history_expanded", bool(e.value)
                ),
            ).classes("w-full bg-white border border-slate-200 rounded"):
                metros_data = COMPARE_DATASET.get("metros", {})

                def _build_series_table(
                    series_key: str,
                    period_label: str,
                    formatter,
                    recent_n: int = 8,
                ) -> tuple[list[dict], list[dict]]:
                    per_metro_maps: list[dict] = []
                    all_periods: list = []
                    for _, rid in slot_titles:
                        entries = metros_data.get(rid, {}).get(series_key, [])
                        p_map = {p: v for p, v in entries}
                        per_metro_maps.append(p_map)
                        for p, _ in entries:
                            if p not in all_periods:
                                all_periods.append(p)
                    all_periods = sorted(all_periods)[-recent_n:]
                    cols = [
                        {"name": "period", "label": period_label, "field": "period", "align": "left"}
                    ] + [
                        {"name": f"m_{i}", "label": title, "field": f"m_{i}", "align": "right"}
                        for i, (title, _) in enumerate(slot_titles)
                    ]
                    rows_out = []
                    for p in reversed(all_periods):
                        r = {"period": str(p)}
                        for i, p_map in enumerate(per_metro_maps):
                            val = p_map.get(p)
                            r[f"m_{i}"] = formatter(val) if val is not None else "N/A"
                        rows_out.append(r)
                    return cols, rows_out

                with ui.column().classes("w-full gap-4 p-2"):
                    ui.label(
                        "Total Crime per 100,000 (Annual — Complete 4-Quarter Years Only)"
                    ).classes("text-sm font-semibold text-slate-800")
                    c_cols, c_rows = _build_series_table(
                        "crime_series", "Year", lambda v: f"{v:,.1f}"
                    )
                    ui.table(columns=c_cols, rows=c_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "Regional Price Parities: All Items (Annual)"
                    ).classes("text-sm font-semibold text-slate-800")
                    r_cols, r_rows = _build_series_table(
                        "rpp_series", "Year", lambda v: f"{v:.2f}"
                    )
                    ui.table(columns=r_cols, rows=r_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "Annual Hours of Delay per Auto Commuter (Annual)"
                    ).classes("text-sm font-semibold text-slate-800")
                    d_cols, d_rows = _build_series_table(
                        "delay_series", "Year", lambda v: f"{v:.1f} hrs"
                    )
                    ui.table(columns=d_cols, rows=d_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "Unemployment Rate Average (Quarterly As-Is)"
                    ).classes("text-sm font-semibold text-slate-800")
                    u_cols, u_rows = _build_series_table(
                        "unemp_series", "Quarter", lambda v: f"{v:.2f}%"
                    )
                    ui.table(columns=u_cols, rows=u_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "BPS New Privately Owned Housing Units Authorized: 1 Unit (Quarterly)"
                    ).classes("text-sm font-semibold text-slate-800")
                    b1_cols, b1_rows = _build_series_table(
                        "bps_1_unit_series", "Quarter", lambda v: f"{v:,.0f}"
                    )
                    ui.table(columns=b1_cols, rows=b1_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "BPS New Privately Owned Housing Units Authorized: 5 Units (Quarterly)"
                    ).classes("text-sm font-semibold text-slate-800")
                    b5_cols, b5_rows = _build_series_table(
                        "bps_5_units_series", "Quarter", lambda v: f"{v:,.0f}"
                    )
                    ui.table(columns=b5_cols, rows=b5_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "Total Population (Annual)"
                    ).classes("text-sm font-semibold text-slate-800")
                    p_cols, p_rows = _build_series_table(
                        "population_series", "Year", lambda v: f"{v:,.0f}"
                    )
                    ui.table(columns=p_cols, rows=p_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")

                    ui.label(
                        "Implicit Regional Price Deflator (Annual — Index: U.S. 2017 = 100)"
                    ).classes("text-sm font-semibold text-slate-800")
                    i_cols, i_rows = _build_series_table(
                        "irpd_series", "Year", lambda v: f"{v:.2f}"
                    )
                    us_irpd_map = dict(COMPARE_DATASET.get("us_irpd_series", []))
                    i_cols.append(
                        {"name": "us_index", "label": "U.S. Index", "field": "us_index", "align": "right"}
                    )
                    for r in i_rows:
                        us_val = us_irpd_map.get(int(r["period"]))
                        r["us_index"] = f"{us_val:.2f}" if us_val is not None else "N/A"
                    ui.table(columns=i_cols, rows=i_rows, row_key="period").props(
                        "flat bordered dense hide-bottom"
                    ).classes("w-full")


@ui.refreshable
def render_predictor_usage_body() -> None:
    """Renders the best-model count bar chart and total predictor appearance bar chart."""
    var_label = VARIABLE_OPTIONS.get(state.dependent_variable, state.dependent_variable)

    with ui.column().classes("w-full gap-4"):
        with ui.card().classes("w-full bg-slate-50 border border-slate-200 shadow-none px-4 py-3"):
            ui.label(
                f"Active Dependent Variable: {var_label} — "
                "Aggregates winning model counts and predictor appearances across all metro areas."
            ).classes("text-xs font-medium text-slate-600")

        with ui.card().classes("w-full p-4"):
            model_counts_fig = build_model_type_counts_figure(
                state.dependent_variable
            )
            ui.plotly(model_counts_fig).classes("w-full h-[380px]")

        with ui.card().classes("w-full p-4"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-4 mb-2"):
                def on_mode_change(e) -> None:
                    if e.value is not None:
                        state.predictor_usage_mode = str(e.value)
                        render_predictor_usage_body.refresh()

                ui.select(
                    options=PREDICTOR_USAGE_MODES,
                    value=state.predictor_usage_mode,
                    label="Predictor View Mode",
                    on_change=on_mode_change,
                ).classes("w-64 bg-white")

                ui.label(
                    "Switch between individual predictor variables and thematic category groupings."
                ).classes("text-xs text-slate-500")

            var_usage_fig, chart_height, multi_category_matches = build_variable_usage_figure(
                state.dependent_variable,
                state.predictor_usage_mode,
            )
            ui.plotly(var_usage_fig).classes("w-full").style(f"height: {chart_height}px;")

            if state.predictor_usage_mode == "consolidated":
                with ui.card().classes(
                    "w-full bg-amber-50 border border-amber-200 shadow-none p-3 mt-2"
                ):
                    if multi_category_matches:
                        ui.label(
                            f"Multi-Category Consolidated Predictors ({len(multi_category_matches)} "
                            "predictors matched multiple categories and are counted in each):"
                        ).classes("text-xs font-semibold text-amber-900 mb-1")
                        for predictor_name, categories in multi_category_matches:
                            ui.label(
                                f"• {predictor_name}  →  {', '.join(categories)}"
                            ).classes("text-xs text-amber-800 ml-2")
                    else:
                        ui.label(
                            "No predictors matched more than one consolidation category for this variable."
                        ).classes("text-xs text-amber-900")


def refresh_all_outputs() -> None:
    """Centralized refresh hook called whenever sidebar inputs change."""
    render_visualization_controls.refresh()
    render_visualization_body.refresh()
    render_compare_metros.refresh()
    render_affordability_analysis.refresh()
    render_predictor_usage_body.refresh()


# --- Persistent Left Sidebar (breakpoint=0 prevents auto-hiding on narrow/split screens) ---
with ui.left_drawer(value=True, fixed=True, bordered=True).props("breakpoint=0").classes(
    "bg-slate-50 p-4 w-80"
) as left_drawer:
    ui.label("Location & Financial Inputs").classes("text-base font-bold text-slate-800 mb-2")

    def on_city_change(e) -> None:
        if e.value is not None:
            state.region_id = int(e.value)
            refresh_all_outputs()

    ui.select(
        options=CITY_OPTIONS,
        value=state.region_id,
        label="Primary Metro Area (City, State)",
        with_input=True,
        on_change=on_city_change,
    ).classes("w-full mb-3")

    def on_dependent_variable_change(e) -> None:
        if e.value is not None:
            state.dependent_variable = str(e.value)
            refresh_all_outputs()

    ui.select(
        options=VARIABLE_OPTIONS,
        value=state.dependent_variable,
        label="Dependent Variable",
        on_change=on_dependent_variable_change,
    ).classes("w-full mb-4")

    ui.separator().classes("my-2")
    ui.label("Monthly Budget Parameters").classes("text-sm font-semibold text-slate-700 mt-2")

    def on_debt_change(e) -> None:
        state.debt_repayment_amt = float(e.value or 0.0)
        refresh_all_outputs()

    ui.number(
        label="Fixed Costs (e.g. Debt, Insurance, Subscriptions)",
        value=state.debt_repayment_amt,
        min=0,
        step=50,
        prefix="$",
        format="%.2f",
        on_change=on_debt_change,
    ).classes("w-full")

    def on_retirement_change(e) -> None:
        state.retirement_contribution_pct = float(e.value or 0.0)
        refresh_all_outputs()

    ui.number(
        label="Roth Retirement / Savings Contributions",
        value=state.retirement_contribution_pct,
        min=0,
        max=100,
        step=0.5,
        suffix="%",
        format="%.1f",
        on_change=on_retirement_change,
    ).classes("w-full")

    def on_other_change(e) -> None:
        state.everything_else_pct = float(e.value or 0.0)
        refresh_all_outputs()

    ui.number(
        label="Everything Else (e.g. Groceries, Vacation)",
        value=state.everything_else_pct,
        min=0,
        max=100,
        step=0.5,
        suffix="%",
        format="%.1f",
        on_change=on_other_change,
    ).classes("w-full")

    def on_filing_status_change(e) -> None:
        if e.value is not None:
            state.filing_status = str(e.value)
            refresh_all_outputs()

    ui.separator().classes("my-2")
    ui.label("Additional Monthly Parameters").classes("text-sm font-semibold text-slate-700 mt-2")

    ui.select(
        options=FILING_STATUS_OPTIONS,
        value=state.filing_status,
        label="Filing Status",
        on_change=on_filing_status_change,
    ).classes("w-full")

    def on_condo_hoa_change(e) -> None:
        state.condo_hoa_fee_amt = float(e.value or 0.0)
        refresh_all_outputs()

    ui.number(
        label="HOA Fees (Condo/Co-Op)",
        value=state.condo_hoa_fee_amt,
        min=0,
        step=25,
        prefix="$",
        format="%.2f",
        on_change=on_condo_hoa_change,
    ).classes("w-full")

    def on_sf_hoa_change(e) -> None:
        state.single_family_hoa_fee_amt = float(e.value or 0.0)
        refresh_all_outputs()

    ui.number(
        label="HOA Fees (Single Family)",
        value=state.single_family_hoa_fee_amt,
        min=0,
        step=25,
        prefix="$",
        format="%.2f",
        on_change=on_sf_hoa_change,
    ).classes("w-full")

def scroll_page_to_top() -> None:
    """Scroll the viewport back to the top whenever the active tab changes."""
    ui.run_javascript(
        "window.scrollTo(0, 0);"
        "document.documentElement.scrollTop = 0;"
        "document.body.scrollTop = 0;"
        "requestAnimationFrame(() => {"
        "  window.scrollTo(0, 0);"
        "  document.documentElement.scrollTop = 0;"
        "  document.body.scrollTop = 0;"
        "});"
    )

def handle_tab_change() -> None:
    """Scroll to top on tab switch, unless navigating to a specific section."""
    target_section = state.pending_scroll_target
    if target_section:
        state.pending_scroll_target = None
        ui.run_javascript(
            f"""
            (() => {{
                const scrollToTarget = (attemptsLeft) => {{
                    const el = document.querySelector('[data-section="{target_section}"]');
                    if (el && el.getBoundingClientRect().height > 0) {{
                        const header = document.querySelector('header');
                        const headerOffset = (header ? header.getBoundingClientRect().height : 0) + 16;
                        const targetY = Math.max(0, el.getBoundingClientRect().top + window.scrollY - headerOffset);
                        window.scrollTo({{ top: targetY, behavior: 'smooth' }});
                        return;
                    }}
                    if (attemptsLeft > 0) {{
                        setTimeout(() => scrollToTarget(attemptsLeft - 1), 60);
                    }}
                }};
                setTimeout(() => scrollToTarget(25), 350);
            }})();
            """
        )
        return
    scroll_page_to_top()


def go_to_affordability_methodology() -> None:
    """Switch to Lifestyle Affordability and scroll to its bottom Methodology section."""
    state.pending_scroll_target = "affordability-methodology"
    tabs.set_value(affordability_tab)


# --- Header & Navigation Tabs ---
with ui.header().classes("bg-slate-900 text-white items-center px-4 py-2 no-wrap"):
    ui.button(icon="menu", on_click=left_drawer.toggle).props("flat round dense color=white")
    ui.image(APP_ICON_PATH).props("fit=contain no-spinner").classes("w-6 h-9 mr-2 shrink-0")
    ui.label("U.S. Metro Housing Forecast & Affordability Dashboard").classes(
        "text-base lg:text-lg font-bold mr-4 shrink-0"
    )
    with ui.tabs(on_change=lambda _: handle_tab_change()).classes("text-white flex-1 min-w-0") as tabs:
        welcome_tab = ui.tab("Welcome")
        viz_tab = ui.tab("Home/Rental Forecasts")
        compare_tab = ui.tab("Compare Metros")
        affordability_tab = ui.tab("Lifestyle Affordability")
        predictor_tab = ui.tab("Model Analysis")
        report_tab = ui.tab("Methodology/Insights")
        citations_tab = ui.tab("Citations")

NAVIGABLE_TABS: dict[str, ui.tab] = {
    "Home/Rental Forecasts": viz_tab,
    "Compare Metros": compare_tab,
    "Lifestyle Affordability": affordability_tab,
    "Model Analysis": predictor_tab,
    "Methodology/Insights": report_tab,
    "Citations": citations_tab,
}

# Allow horizontal scrolling on the page body
ui.query("body").classes("overflow-x-auto")

# --- Main Tab Panels ---
with ui.tab_panels(tabs, value=welcome_tab).classes("w-full min-w-[960px] p-4"):
    with ui.tab_panel(welcome_tab):
        render_welcome_tab(tabs, NAVIGABLE_TABS)

    with ui.tab_panel(viz_tab):
        with ui.column().classes("w-full gap-4"):
            render_visualization_controls()
            render_visualization_body()

    with ui.tab_panel(compare_tab):
        render_compare_metros()

    with ui.tab_panel(affordability_tab):
        render_affordability_analysis()

    with ui.tab_panel(predictor_tab):
        render_predictor_usage_body()

    with ui.tab_panel(report_tab):
        report_group = ExpansionGroupController()
        with ui.column().classes("w-full gap-4"):
            with ui.row().classes("w-full justify-end"):
                report_group.make_button()

            with ui.card().classes("w-full p-2"):
                with report_group.add("Purpose", value=False):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")
                        render_purpose_content()

            with ui.card().classes("w-full p-2"):
                with report_group.add("Methodology", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")

                        with ui.column().classes("w-full gap-3 text-sm text-slate-600 leading-relaxed"):
                            ui.label("City Selection & Data Scope").classes(
                                "text-base font-semibold text-slate-800"
                            )
                            ui.label(
                                """Initially, my project was going to include around 17 metropolitan statistical areas (MSAs) that I was interested in learning more about for relocation and vacation purposes. Later on, however, I realized that
                                it would be more prudent and interesting to consider at least one MSA from each state, as this ensures that no stone is left unturned. I generally selected each city by zipping around Google Maps, slowly but surely going through every state
                                and finding large population centers in locations I found to be interesting. Most of these areas were the largest MSA within their state, but not all of them are (such as Casper, WY and Atlantic City, NJ).
                                I likely should have double-checked whether Zillow (my selected source for housing/rental price data) had an adequate number of observations for some of these MSAs, as the rental data was insufficient for some localities (more on this later).
                                Unfortunately, I didn't realize this until later on in my project where it wasn't practical to add in new cities so I instead trained models on the single-family home and condo/co-op prices which all did have a sufficient number of observations (and skipping the rental parts)."""
                            )
                            ui.label(
                                """As I was unsure of what would actually have an effect on housing/rental prices for various MSAs, I opted to cast as wide of a net as possible when searching for data sources.
                                The content of the data I selected spans topics including total crime (property and violent), builder sentiment, new housing permits authorized, personal consumption expenditures, employment and wages, regional price parities,
                                electricity/natural gas sales and prices, traffic congestion, state and national GDP, airport traffic, national park recreation visits (for National Parks and Monuments within a 2-hour driving distance of the MSA),
                                and university enrollment (for selected MSAs with a smaller population)."""
                            )
                            ui.label(
                                """Where possible, I attempted to collect data at the MSA-level since that would (theoretically) have the highest likelihood of having a meaningful relationship with MSA-level housing/rental prices. However, if I couldn't find
                                the data at the MSA-level then I would add it at the state level or regional level where possible. National-level macroeconomic factors such as GDP, 30-year mortgage rate, federal funds rate, gasoline and diesel prices,
                                copper prices, lumber prices, and construction material prices were included to control for major national effects that may not be picked up at the MSA or state level."""
                            )

                            ui.label("Data Cleaning & Crime Data Collection").classes(
                                "text-base font-semibold text-slate-800 mt-2"
                            )
                            ui.label(
                                "The following general cleaning steps were applied to the data collected:"
                            )
                            with ui.column().classes("w-full gap-2.5 pl-4"):
                                ui.label(
                                    "1. Annual data was converted to quarterly using linear interpolation, "
                                    "except for state taxes which remained the same throughout each year."
                                )
                                ui.label(
                                    "2. Daily, weekly, biweekly, and monthly data were converted to quarterly by "
                                    "calculating the average value based on the data points associated within each "
                                    "quarter. However, the sum was calculated instead for total values (such as total crime)."
                                )
                                with ui.element("div").classes("w-full text-sm text-slate-600 leading-relaxed"):
                                    ui.label(
                                        "3. If a series had a frequency of quarterly or higher and was not originally "
                                        'seasonally adjusted, then seasonal adjustment was performed "by using the '
                                        "'statsmodels' library from Python with default parameter settings. The package "
                                        'uses the U.S. Bureau of the Census X-13ARIMA-SEATS Seasonal Adjustment Program"'
                                    ).classes("inline mr-1")
                                    ui.label("(").classes("inline")
                                    ui.link(
                                        "Federal Reserve Bank of St. Louis, FRED, Series SEAT653BPPRIVSA",
                                        "https://fred.stlouisfed.org/series/SEAT653BPPRIVSA",
                                        new_tab=True,
                                    ).classes("inline text-blue-700 hover:text-blue-900 underline")
                                    ui.label(").").classes("inline")
                                    ui.label(" If seasonal adjustment failed for any reason, the series was left unadjusted.").classes("inline")

                            ui.label(
                                """Unfortunately, it took a significant amount of additional work to both collect and organize the total crime data. This is because there were numerous reporting shifts which occurred over the years, and the only reliable source
                                tracking this data at a level I could work with ranged from 1960 to 2024. While I likely could have worked with just this data, as I had also used traffic congestion data which ends in 2024, I knew that the crimes were tracked
                                by the FBI and still publicly available, so I ended up falling for the classic sunk cost fallacy and spent multiple days going down the FBI crime data rabbit hole. I originally found their master file for 2025, which seemed very promising but
                                their included SQL script (which was needed to actually set up the data in a usable format) was broken and I tried prompt engineering fixes for it using Gemini Hydrogen 4.0 just for new errors to show up. Thankfully, though, Gemini Hydrogen 4.0
                                did suggest to use the FBI's API to get the crime data needed. With literally no other way to find the data I needed for all of the MSAs I was interested in, I had to use Python to loop through agency-level API requests for each individual crime for each specified date range.
                                With 7,076 law enforcement agencies, 7 quarters worth of dates (2025 Q1 - 2026 Q3), and 14 different crimes a grand total of 693,448 API requests were made by running the API request code on two separate machines and leaving them both running overnight for days on end.
                                For other datasets I wouldn't have put in this much effort to get the most recent, up-to-date information but I truly believed that crime rate would be one of the most interesting and useful predictors for housing and rental prices. This hypothesis primarily
                                stemmed from my observation in Virginia where less safe neighborhoods and cities (such as Portsmouth, VA where I grew up) were much cheaper than their safer counterparts (I'm looking at you, Chesapeake, VA and Virginia Beach, VA).
                                """
                            )

                            ui.label("Database Alignment & Feature Selection").classes(
                                "text-base font-semibold text-slate-800 mt-2"
                            )
                            ui.label(
                                """Once all of the data was collected and stored in a database, I developed individual tables containing all of the data associated with each city. This involved using any matching key possible, including the city name, state, region ID, airport codes, and variations of MSA codes.
                                After compiling all of the city tables, some predictors were then lagged/shifted back by as many times as needed to have an observation present for 2026 Q3. This is because I wanted to ensure that models that rely on existing predictor values can still use these variables for forecasting
                                if they are still useful after these lags. If I hadn't done this shift, then I wouldn't have been able to include interesting predictors like traffic congestion (ended in 2024), regional price parities (ended in 2024), and personal consumption expenditures (ended in 2025).
                                """
                            )

                            ui.label(
                                """Before being included for models, all variables were evaluated for stationarity using the Kwiatkowski–Phillips–Schmidt–Shin (KPSS) unit root test. Nonstationary series were first differenced, although Real GDP (GDPC1 from FRED) was transformed using a growth rate.
                                Afterward, the caret library in R was used to programmatically remove all variable pairings with a correlation of 0.9 or higher. Additional unnecessary variables were filtered out using an Elastic Net model (with α = 0.7 using the 1 standard error fit) followed by a stepwise selection model using the olsrr ols_step_both_p function.
                                This multi-stage approach to remove multicollinearity was performed because the Elastic Net model sometimes kept too many variables, causing errors downstream and for some models to not be fitted.
                                It should be noted that variables were considered for principal component analysis (after being transformed for stationarity if necessary), as PCA was used as a dimensionality reduction method.
                                """
                            )

                            ui.label("Modeling & Evaluation").classes(
                                "text-base font-semibold text-slate-800 mt-2"
                            )
                            ui.label(
                                """I chose to include autoregressive integrated moving average (ARIMA) and state space (both level and trend) models to serve as a baseline as they only rely on the dependent variable.
                                Both vector autoregression (VAR) and dynamic factor models (DFM) were fitted using the full, most up-to-date data as they project forward into future periods.
                                The regression with ARIMA errors and neural network autoregressive (NNETAR) models were fitted using data which was shifted back by at least 4 quarters (and more for data with observations ending earlier than 2026 Q3)
                                because they generate forecasts based on existing observations. All models were trained on available observations up through 2025 Q3 and tested on the corresponding dependent variable values from 2025 Q4 through 2026 Q3.
                                The five performance metrics used to evaluate each model are:
                                """
                            )

                            with ui.column().classes("w-full gap-1 pl-4"):
                                ui.label("1. Root Mean Square Error (RMSE)")
                                ui.label("2. Mean Absolute Error (MAE)")
                                ui.label("3. Mean Squared Logarithmic Error (MSLE)")
                                ui.label("4. Symmetric Mean Absolute Percentage Error (sMAPE)")
                                ui.label("5. Mean Absolute Scaled Error (MASE)")

                            ui.label(
                                "The best model for a given home/rental price and city was determined using the following "
                                "process: if a model has the best performance for at least 3 metrics, then it is considered "
                                "the best by default. Otherwise, the model with the lowest sMAPE value "
                                "is chosen as the best. This is because sMAPE is harsher toward under-forecasts, which "
                                "would otherwise lead to lower income estimates when analyzing affordability (overestimating "
                                "is preferred to underestimating)."
                            )

                            ui.label(
                                """Individual DFM and NNETAR models were fitted using 2-7 principal components and (for DFM only) VAR lags of up to 6.
                                Only the best DFM and NNETAR model from these combinations (based on the performance metric methodology outlined above) was considered for comparison against the other models. I originally attempted to fit NNETAR models without
                                using principal components (and instead passing all applicable predictors into the model) but ran into errors because there were too many weights (and it was a best practice to switch to PCA because there were more potential predictors than
                                dependent variable observations). For some dependent variable and MSA combinations, there were no current or shifted predictors that survived the multicollinearity removal process.
                                Models reliant on these predictors were not fitted for those dependent variable and MSA combinations. However, all applicable models were fitted when possible."""
                            )

                            with ui.element("div").classes("w-full text-sm text-slate-600 leading-relaxed"):
                                ui.label(
                                    "The variable selection and modeling process was performed/attempted for 62 metropolitan areas and 4 dependent variables (SF Home Price/Rental, MF Rental, and Condo/Co-Op). "
                                    "All forecasts, performance metrics, and important coefficients/variables were saved to a database for use in this dashboard. It was straightforward to save which variables were used in "
                                    "VAR and Regression with ARIMA errors, but there wasn't a definitive cutoff for determining the most important variables used in each of the principal components. "
                                    "As I saw in a"
                                ).classes("inline mr-1")
                                ui.link(
                                    "University of Virginia article on principal component analysis",
                                    "https://library.virginia.edu/data/articles/principal-component-analysis-pca",
                                    new_tab=True,
                                ).classes("inline text-blue-700 hover:text-blue-900 underline mr-1")
                                ui.label(
                                    "that the variable with the largest absolute loading contributes the most to that principal component, "
                                    "I decided to consider the variables with the 3 largest contributions for each principal component used in the best DFM/NNETAR models as important predictors for those models."
                                ).classes("inline")

                            with ui.element("div").classes("w-full text-sm text-slate-600 leading-relaxed"):
                                ui.label(
                                    "For information on how pre-tax income was estimated based on each forecast, see the"
                                ).classes("inline mr-1")
                                ui.label(
                                    "bottom of the Lifestyle Affordability page"
                                ).classes(
                                    "inline text-blue-700 hover:text-blue-900 underline cursor-pointer"
                                ).on("click", go_to_affordability_methodology)
                                ui.label(".").classes("inline")

            with ui.card().classes("w-full p-2"):
                with report_group.add("Insights", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")

                        with ui.column().classes("w-full gap-3 text-sm text-slate-600 leading-relaxed"):
                            ui.label(
                                """I will preface this section by mentioning that the insights below are far from what is available on this dashboard. Given how many cities were included, there is a lot of potential for
                                regional insights. However, I unfortunately don't have the time to write about all of these cities in-depth, especially when there are insights to be gained from the estimated pre-tax income based on each dependent variable estimate
                                and 557,845 4-city combinations that can be compared based on forecasted price and quality of life metrics. Given that insights will vary on a per-user basis
                                (as people in different stages of their lives and careers and marital status will all have different uses for this tool and different cities that they are interested in moving to), I will limit my written insight portion to
                                a meta-analysis of the best models/most useful predictors and my overall thoughts about the functionality/usefulness of this dashboard."""
                            )

                            ui.label("Model Performance & Most Frequent Predictors").classes(
                                "text-base font-semibold text-slate-800 mt-2"
                            )
                            ui.label(
                                """As shown on the Model Analysis page, it can be seen that the dynamic factor model was most frequently the best model among all dependent variables. This is rather surprising to me as I had expected the Neural Network Autoregressive model to perform better,
                                primarily because it is a 'fancier' model but this might be due to the fact that the DFM model benefits from using the absolute most recent data (as recent as 2026 Q3) for forecasting purposes whereas the NNETAR model was working with data as recent as 2025 Q3, meaning
                                that it wasn't able to respond to immediate changes in the regional/national macroeconomic environment when generating a forecast. However, it can also be seen that NNETAR was the second-most frequent best model for all dependent variable types except for
                                single-family home price, where it was a very close third place (VAR was the best 12 times for single-family home price whereas NNETAR was the best 11 times). This indicates that the lion's share of best models were based on principal components,
                                which may indicate that either these are the best model types for forecasting home/rental prices in general or that my alternative variable selection methodology was flawed in some way (which wouldn't be a surprise to me, but I did try my best)."""
                            )

                            ui.label(
                                """It's exciting that the univariate models (ARIMA, State Space) were in the minority of best fitted models. This suggests that there is indeed a real relationship between some of the predictors I included in my overall dataset and MSA-level home/rental prices.
                                Of the predictors which seemed to appear the most, personal consumption expenditures was included by far the most times for all dependent variables in the best models (of the models based on principal components or predictors).
                                This suggests that the direction/change in overall price of goods and services can help inform the direction in which home/rental prices will change, which is interesting since it would also be plausible for price levels to change at the same time (suggesting that the housing market might just move slower).
                                PCE was followed by housing/rental predictors, especially the NAHB housing market index, national traffic of prospective buyers, and present sales of new single-family homes. The home vacancy, rental vacancy, and homeownership rates at the state-level from FRED also appeared
                                quite a bit alongside the new privately owned housing units authorized. It's not surprising that housing/rental factors would be a good indicator of future housing prices, but it helps confirm that these metrics are indeed valuable for understanding the direction of the future housing market.
                                Employment and wages made the third most frequent appearances across all dependent variables, which follows my original intuition that home and rental prices are related to the overall growth/decline of the local economy."""
                            )

                            ui.label("Unexpected Findings (Electricity & Crime)").classes(
                                "text-base font-semibold text-slate-800 mt-2"
                            )
                            ui.label(
                                """What I did not expect at all, however, is for electricity sales and prices to be the fourth most frequent predictor to appear in the best models for single-family and condo/co-op home prices. I had included this predictor on a whim as I had found the dataset while looking for other data,
                                but didn't expect anything of it. What's even more interesting is that it did not appear nearly as much in the best models for single-family and multi-family monthly rent. This suggests, to me at least, that some relationship (or confounding factor)
                                exists between homeowners and electricity sales/prices that is reflected in the future home price. If I'm being totally honest here, I can't really think of a good explanation for this one since both homeowners and renters pay for electricity.
                                This is something that might be worth investigating in the future (or who knows, it may be spurious)."""
                            )

                            ui.label(
                                """One variable that I really expected to appear significantly in the models is total crime. I really expected to see a relationship between crime and home/rental prices given what I've seen locally, but it seems like people
                                just don't care about crime rate at the MSA-level. I mainly wanted it to have an effect because of how much effort I put into collecting the crime data, but at least it was useful for the quality of life page on this dashboard. Crime didn't appear in any of the best models for single-family home price, 1 time each in both the single-family and multi-family rent models, and a whopping 7 times in the best condo/co-op models.
                                Here are the two potential reasons I can think of for why total crime effectively has no predictive power for home/rental prices: crime matters at the neighborhood level (not the MSA level, which includes both safe suburbs and higher-crime urban cores) and people are primarily moving to the city where they can get a job and they don't think about the crime rate."""
                            )

                            ui.label("Dashboard & Relocation Takeaways").classes(
                                "text-base font-semibold text-slate-800 mt-2"
                            )
                            ui.label(
                                """Overall, I'm really happy with how this project turned out. I had a lot of fun working on this and learned a lot more about what U.S. cities have to offer.
                                I originally only planned to show the forecasts from the best model on the Home/Rental Forecasts tab but realized that you can gain more information by seeing how close all of the models were to each other.
                                When all the models, including the best model, are going in the same direction then I'm able to feel a bit more confident in the prediction. Additionally, I have found the Quality of Life Comparison section (on the Compare Metros page) to be really
                                useful in comparing a snapshot of each city. While not everything is captured (such as geography, entertainment/attractions, or culture), it's still been very useful to compare most of the quantifiable metrics that affect your overall quality of life.
                                The single biggest thing I've hated about living in Washington, D.C. is being stuck in traffic all the time. I can't even begin to count how many times I have lost my mind while driving to and from work... When comparing D.C. and Norfolk, VA (where I grew up), it's easy to see that my general day-to-day life has downgraded.
                                The Norfolk area has much less traffic, cheaper items (for reference, I was able to get a microwaveable meal for $3.49 while visiting my parents and the same item costs $6.49 at the same store in D.C.), and cheaper homes.
                                I was a bit surprised to see that the crime rate per 100,000 was very similar between the two metro areas, since I have felt pretty safe while in the D.C. area, but overall the spider plots reflect my feelings about quality of life as someone who has lived in both areas before."""
                            )

                            ui.label(
                                """I also enjoy being able to compare the historical trends of the four chosen cities and a selection of additional quality of life metrics, including some which are not suitable for the spider chart as the metrics are most useful for understanding trends over time (total population, implicit regional price deflator, housing permits authorized).
                                It's also the only section where all four of the selected home/rental price forecasts can be compared against other cities, while also being able to view the full historical trend. It's interesting to see that the D.C. area's
                                single family home prices have remained fairly flat for the past couple of years, and the model predictions suggest that it will remain flat into 2027 as well. Unfortunately, I still can't afford to buy a home up here as seen in the Lifestyle Affordability section.
                                To maintain my current lifestyle where I spend $2,000 on fixed costs with 15% of my income going toward Roth Retirement and 25% spent on everything else, I would need an annual income of $145,561.62 per year to afford a Condo/Co-Op (assuming a $500/month HOA fee)
                                or an eye-watering $193,032.80 for a single family home in 2027 Q3. No way is that happening, so I shall continue to live here as a renter (especially given that I plan to move out of the area within the next decade)."""
                            )

                            ui.label(
                                """Based on a combination of what I've seen on the quality of life and lifestyle affordability, both Jackson, MS and Cincinnati, OH seem to offer the best overall balance for me in terms of affordability, safety, cost of living, traffic congestion, and employment opportunities.
                                Unfortunately, the one thing that both cities have in common is a lack of proximity to interesting bits of nature, or in other words their surrounding geography isn't terribly interesting. I'm a very big fan of the western deserts, Rocky Mountains, and national parks galore. I very much value driving access
                                to interesting outdoor activities, and the west coast offers exactly what I need (and one of the few metrics I do not have a quantifiable measure for). Unfortunately, cities like Denver, San Francisco, and Los Angeles don't perform well on a
                                majority of the quality of life and affordability metrics (although I gotta shout out San Francisco for the very low total crime rate). Out of the cities on the western side of the United States, it seems like Salt Lake City is the best of the worst
                                given its low unemployment rate and traffic congestion. While geographically not in as great of a spot since it is really only close to one national park, Tucson may be the best compromise available for quality of life and interesting outdoor activities.
                                It's got great or decent metrics for nearly everything (including lifestyle affordability, with an estimated $121,618.02 annual income needed to afford a single family home in 2027 Q3 while maintaining my current lifestyle), I'd just have to find a job given its abysmally high unemployment rate of 5.02%."""
                            )

                            ui.label(
                                """And I think that should be just about everything I was interested in writing about regarding my insights from this project. I intend to continue my city exploration using this dashboard, Google Maps, and just about any other resource I can
                                get my hands on. I've really enjoyed working on this project, and am rather surprised that I was able to pull off so much given how little free time I've had available since last November. Hopefully you've found this to be just as interesting and/or useful
                                as I have. There are a lot of cities to explore, trends to uncover, and cost-benefit tradeoffs to be made."""
                            )

            with ui.card().classes("w-full p-2"):
                with report_group.add("Next Steps (if I had more time)", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")

                        with ui.column().classes("w-full gap-3 text-sm text-slate-600 leading-relaxed"):
                            ui.label(
                                "Just in case, below is a brief list of next steps I would try if I had more time to dedicate to this project. I might do some of them in the future just for fun!"
                            )

                            next_steps: list[tuple[str, str]] = [
                                (
                                    "1. Collect more data (more cities, more predictors)",
                                    "There are so many more cities that I can add here, and a few that I wish I had added (such as Boise City, Bozeman, San Diego, and El Paso)",
                                ),
                                (
                                    "2. Improve quality of life metrics",
                                    "While the current metrics are useful from a day-to-day perspective, they don't tell the full story (primarily geography, areas of interest, activities/institutions of interest)",
                                ),
                                (
                                    "3. Try different lag combinations",
                                    "I didn't try including any additional variable lags outside of the lags used in VAR and the shifts necessary to align all of the row observations",
                                ),
                                (
                                    "4. Try more model types",
                                    "I wish I had tried 1 or 2 more unique models, especially an ensemble model based on the models I have already fit",
                                ),
                                (
                                    "5. Use rolling window for train/test validation",
                                    "I wish I had the time to implement this as it would help me feel more confident in the performance of my models, but it wasn't practical to implement given the sheer volume of models I needed to fit already",
                                ),
                                (
                                    "6. Add local income tax to applicable pre-tax income estimates",
                                    "Currently my pre-tax estimates are based on federal income tax, state income tax, FICA payroll taxes, and local property tax",
                                ),
                            ]

                            with ui.column().classes("w-full gap-1.5 pl-4"):
                                for step_title, step_desc in next_steps:
                                    with ui.element("div").classes(
                                        "w-full text-sm text-slate-600 leading-relaxed"
                                    ):
                                        ui.label(f"{step_title} —").classes(
                                            "inline font-semibold text-slate-800 mr-1"
                                        )
                                        ui.label(step_desc).classes("inline")

            with ui.card().classes("w-full p-2"):
                with report_group.add("AI Usage", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")
                        ui.label(AI_USAGE_TEXT).classes(
                            "text-sm text-slate-600 leading-relaxed"
                        )

    with ui.tab_panel(citations_tab):
        citations_group = ExpansionGroupController()
        with ui.column().classes("w-full gap-4"):
            with ui.row().classes("w-full justify-end"):
                citations_group.make_button()

            with ui.card().classes("w-full p-2"):
                with citations_group.add("AI Usage", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")
                        ui.label(AI_USAGE_TEXT).classes(
                            "text-sm text-slate-600 leading-relaxed"
                        )

            with ui.card().classes("w-full p-2"):
                with citations_group.add("Citations", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")

                        data_sources: list[tuple[str, str, list[str]]] = [
                            (
                                "University of Virginia",
                                "Principal Component Analysis",
                                [
                                    "https://library.virginia.edu/data/articles/principal-component-analysis-pca",
                                ],
                            ),
                        ]

                        with ui.column().classes("w-full gap-4"):
                            for source_name, datasets, urls in data_sources:
                                with ui.column().classes(
                                    "w-full gap-1 pl-3 border-l-2 border-blue-600"
                                ):
                                    ui.label(source_name).classes(
                                        "text-base font-semibold text-slate-800"
                                    )
                                    ui.label(datasets).classes(
                                        "text-sm text-slate-600 leading-relaxed"
                                    )
                                    with ui.column().classes("w-full gap-0.5 mt-0.5"):
                                        for url in urls:
                                            ui.link(url, url, new_tab=True).classes(
                                                "text-sm text-blue-700 hover:text-blue-900 underline break-all"
                                            )

            with ui.card().classes("w-full p-2"):
                with citations_group.add("Data Sources", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")

                        data_sources: list[tuple[str, str, list[str]]] = [
                            (
                                "Zillow",
                                "Condo/Co-Op Home Prices, Single-Family Home Prices, Single-Family Rent, Multi-Family Rent",
                                [
                                    "https://www.zillow.com/research/data/",
                                ],
                            ),
                            (
                                "Bureau of Economic Analysis",
                                "Implicit Regional Price Deflator, Regional Price Parities, Personal Consumption Expenditures, State GDP",
                                [
                                    "https://www.bea.gov/data/by-place-county-metro-local",
                                ],
                            ),
                            (
                                "Bureau of Labor Statistics",
                                "Quarterly Census of Employment and Wages, Metropolitan Area Employment and Unemployment",
                                [
                                    "https://www.bls.gov/cew/downloadable-data-files.htm",
                                    "https://www.bls.gov/web/metro.supp.toc.htm",
                                ],
                            ),
                            (
                                "Bureau of Transportation Statistics",
                                "U.S. Airline Traffic by Airport",
                                [
                                    "https://www.bts.gov/browse-statistical-products-and-data/state-transportation-statistics/us-airline-traffic-airport",
                                ],
                            ),
                            (
                                "Census Bureau",
                                "Building Permits Survey - Housing Permits Authorized, American Community Survey - Table S1901 Income in the Past 12 Months (2025)",
                                [
                                    "https://www.census.gov/construction/bps/index.html",
                                    "https://data.census.gov/table/ACSST1Y2025.S1901?t=Income+(Households,+Families,+Individuals)&g=010XX00US$0400000&tp=true",
                                ],
                            ),
                            (
                                "Energy Information Administration",
                                "Electricity, Natural Gas",
                                [
                                    "https://www.eia.gov/opendata/",
                                ],
                            ),
                            (
                                "Federal Bureau of Investigation",
                                "Offenses Known 2025-2026 (Exclusively used their API for data, but this link was useful for better understanding the data)",
                                [
                                    "https://cde.ucr.cjis.gov/LATEST/webapp/#/pages/downloads",
                                ],
                            ),
                            (
                                "Google Trends",
                                "Relative Interest",
                                [
                                    "https://trends.google.com/trends/",
                                ],
                            ),
                            (
                                "Institute on Taxation and Economic Policy",
                                "Historical State Tax Rate Data",
                                [
                                    "https://itep.org/historical-state-tax-rate-data/",
                                ],
                            ),
                            (
                                "Jacob Kaplan's Concatenated Files",
                                "Offenses Known (Total Crime) up through 2024",
                                [
                                    "https://www.icpsr.umich.edu/sites/icpsr/view/studies/100707/versions/V22",
                                ],
                            ),
                            (
                                "Lincoln Institute of Land Policy",
                                "State Property Taxes 2025",
                                [
                                    "https://www.lincolninst.edu/publications/other/50-state-property-tax-comparison-study-2025/",
                                ],
                            ),
                            (
                                "National Association of Home Builders",
                                "NAHB/Wells Fargo Housing Market Index",
                                [
                                    "https://www.nahb.org/news-and-economics/housing-economics/indices/housing-market-index",
                                ],
                            ),
                            (
                                "National Park Service",
                                "National Park/Monument Recreational Visits (My data was obtained using the first link, which isn't working at the moment. The second link appears to contain the same data but it is formatted differently)",
                                [
                                    r"https://irma.nps.gov/Stats/SSRSReports/Park%20Specific%20Reports/Visitation%20by%20Month?Park=CHIS",
                                    "https://irma.nps.gov/DataStore/Reference/Profile/2317666"
                                ],
                            ),
                            (
                                "Texas A&M Transportation Institute",
                                "Urban Mobility Report (Traffic Congestion)",
                                [
                                    "https://mobility.tamu.edu/umr/data-and-trends/",
                                ],
                            ),
                        ]

                        with ui.column().classes("w-full gap-4"):
                            for source_name, datasets, urls in data_sources:
                                with ui.column().classes(
                                    "w-full gap-1 pl-3 border-l-2 border-blue-600"
                                ):
                                    ui.label(source_name).classes(
                                        "text-base font-semibold text-slate-800"
                                    )
                                    ui.label(datasets).classes(
                                        "text-sm text-slate-600 leading-relaxed"
                                    )
                                    with ui.column().classes("w-full gap-0.5 mt-0.5"):
                                        for url in urls:
                                            ui.link(url, url, new_tab=True).classes(
                                                "text-sm text-blue-700 hover:text-blue-900 underline break-all"
                                            )

            fred_series = repo.get_fred_series()
            fred_series_entries = build_fred_series_entries(
                fred_series,
                FRED_GROUP_HEADERS,
            )

            with ui.card().classes("w-full p-2"):
                with citations_group.add(
                    "Data Sources - Federal Reserve Bank of St. Louis FRED Series Codes",
                    value=True,
                    caption=f"{len(fred_series)} series",
                ):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")

                        with ui.column().classes("w-full gap-2"):
                            if not fred_series_entries:
                                ui.label(
                                    "No FRED series codes found in fred_info."
                                ).classes("text-sm text-slate-500 italic")
                            else:
                                for entry_label, group_items in fred_series_entries:
                                    if group_items is not None:
                                        with ui.expansion(
                                            entry_label,
                                            caption=f"{len(group_items)} series",
                                            value=False,
                                        ).props(
                                            'dense header-class="text-base font-semibold text-slate-800"'
                                        ).classes(
                                            "w-full border-l-2 border-blue-600 bg-slate-50 rounded-r"
                                        ):
                                            with ui.column().classes(
                                                "w-full gap-1 pl-4 pr-3 py-2"
                                            ):
                                                for series_text in group_items:
                                                    ui.label(series_text).classes(
                                                        "text-sm text-slate-600 leading-relaxed"
                                                    )
                                    else:
                                        ui.label(entry_label).classes(
                                            "text-sm text-slate-600 leading-relaxed pl-3 border-l-2 border-slate-300"
                                        )

            with ui.card().classes("w-full p-2"):
                with citations_group.add("Icons & Visual Assets", value=True):
                    with ui.column().classes("w-full px-4 pb-4 pt-1"):
                        ui.separator().classes("mb-3")
                        with ui.row().classes("items-center gap-1 flex-wrap"):
                            ui.label(
                                'Application icon ("House on fire" public domain vector clipart) sourced from Public Domain Vectors:'
                            ).classes("text-sm text-slate-600 leading-relaxed")
                            ui.link(
                                "https://publicdomainvectors.org/en/free-clipart/House-on-fire/78258.html",
                                "https://publicdomainvectors.org/en/free-clipart/House-on-fire/78258.html",
                                new_tab=True,
                            ).classes("text-sm text-blue-700 hover:text-blue-900 underline break-all")


if __name__ in {"__main__", "__mp_main__"}:

    ui.run(
        title="Housing Forecast Dashboard",
        favicon=APP_ICON_PATH,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8080)),
        reload=os.environ.get("DEV_RELOAD", "false").lower() == "true",
    )