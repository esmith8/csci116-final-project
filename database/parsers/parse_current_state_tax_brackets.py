"""Generated using Gemini Hydrogen 4.0 - Parse current state income tax brackets/deductions CSV and build federal tax tables."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

STATE_NAME_TO_ABBR: dict[str, str] = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY", "Washington DC": "DC", "District of Columbia": "DC",
}


def parse_current_state_tax_brackets(
    current_state_tax_brackets_path: Path | str,
    tax_year: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse state tax CSV and build federal tax tables.

    Returns:
        (
            state_income_tax_brackets_df,
            state_income_tax_deductions_df,
            federal_income_tax_brackets_df,
            federal_standard_deductions_df,
        )
    """

    def _parse_currency_amount(val) -> float:
        """Convert '$16,100' -> 16100.0; return 0.0 for 'n.a.', tax credits, or NaN."""
        if pd.isna(val):
            return 0.0
        s = str(val).strip()
        if not s or s.lower().startswith("n.a") or "credit" in s.lower():
            return 0.0
        cleaned = re.sub(r"[^0-9.]", "", s)
        return float(cleaned) if cleaned else 0.0

    def _parse_rate_percent(val) -> float | None:
        """Convert '5.75%' -> 0.0575; return None for non-numeric rows ('none', NaN, text)."""
        if pd.isna(val):
            return None
        s = str(val).strip().lower()
        if not s or s in {"none", "n.a.", "n.a"} or "capital gains" in s:
            return None
        cleaned = re.sub(r"[^0-9.]", "", s)
        return float(cleaned) / 100.0 if cleaned else None

    raw_df = pd.read_csv(current_state_tax_brackets_path)

    col_state = raw_df.columns[0]
    col_single_rate = raw_df.columns[1]
    col_single_bracket = raw_df.columns[3]
    col_joint_rate = raw_df.columns[4]
    col_joint_bracket = raw_df.columns[6]
    col_std_ded_single = raw_df.columns[7]
    col_std_ded_joint = raw_df.columns[8]
    col_exemp_single = raw_df.columns[9]
    col_exemp_joint = raw_df.columns[10]
    col_exemp_dep = raw_df.columns[11]

    state_blocks: list[dict] = []
    current_block: dict | None = None

    for _, row in raw_df.iterrows():
        raw_state = str(row[col_state]).strip()
        if not raw_state.startswith("- "):
            clean_name = re.sub(r"\s*\([^)]*\)\s*$", "", raw_state).strip()
            abbr = STATE_NAME_TO_ABBR.get(clean_name)
            if abbr is None:
                raise ValueError(f"Unrecognized state name in CSV: {clean_name!r}")

            first_rate_str = (
                str(row[col_single_rate]).strip().lower()
                if pd.notna(row[col_single_rate])
                else ""
            )
            if first_rate_str == "none":
                tax_type = "none"
            elif "capital gains" in first_rate_str:
                tax_type = "capital_gains_only"
            else:
                tax_type = "graduated"

            current_block = {
                "state": abbr,
                "state_full": clean_name,
                "tax_type": tax_type,
                "std_ded_single_raw": "" if pd.isna(row[col_std_ded_single]) else str(row[col_std_ded_single]).strip(),
                "std_ded_joint_raw": "" if pd.isna(row[col_std_ded_joint]) else str(row[col_std_ded_joint]).strip(),
                "exemp_single_raw": "" if pd.isna(row[col_exemp_single]) else str(row[col_exemp_single]).strip(),
                "exemp_joint_raw": "" if pd.isna(row[col_exemp_joint]) else str(row[col_exemp_joint]).strip(),
                "exemp_dep_raw": "" if pd.isna(row[col_exemp_dep]) else str(row[col_exemp_dep]).strip(),
                "single_raw_brackets": [],
                "joint_raw_brackets": [],
            }
            state_blocks.append(current_block)

        if current_block is None or current_block["tax_type"] in {"none", "capital_gains_only"}:
            continue

        s_rate = _parse_rate_percent(row[col_single_rate])
        if s_rate is not None and pd.notna(row[col_single_bracket]):
            s_min = _parse_currency_amount(row[col_single_bracket])
            current_block["single_raw_brackets"].append((s_min, s_rate))

        j_rate = _parse_rate_percent(row[col_joint_rate])
        if j_rate is not None and pd.notna(row[col_joint_bracket]):
            j_min = _parse_currency_amount(row[col_joint_bracket])
            current_block["joint_raw_brackets"].append((j_min, j_rate))

    state_bracket_rows: list[dict] = []
    state_deduction_rows: list[dict] = []

    for blk in state_blocks:
        if (
            blk["tax_type"] == "graduated"
            and len(blk["single_raw_brackets"]) == 1
            and blk["single_raw_brackets"][0][0] == 0.0
        ):
            blk["tax_type"] = "flat"

        for filing_status, raw_list, std_raw, ex_raw in [
            ("single", blk["single_raw_brackets"], blk["std_ded_single_raw"], blk["exemp_single_raw"]),
            ("married_joint", blk["joint_raw_brackets"], blk["std_ded_joint_raw"], blk["exemp_joint_raw"]),
        ]:
            state_deduction_rows.append(
                {
                    "state": blk["state"],
                    "state_full": blk["state_full"],
                    "filing_status": filing_status,
                    "tax_type": blk["tax_type"],
                    "standard_deduction": _parse_currency_amount(std_raw),
                    "standard_deduction_raw": std_raw,
                    "personal_exemption": _parse_currency_amount(ex_raw),
                    "personal_exemption_raw": ex_raw,
                    "dependent_exemption_raw": blk["exemp_dep_raw"],
                }
            )

            if not raw_list:
                state_bracket_rows.append(
                    {
                        "state": blk["state"],
                        "state_full": blk["state_full"],
                        "filing_status": filing_status,
                        "bracket_order": 1,
                        "rate": 0.0,
                        "rate_pct": 0.0,
                        "bracket_min": 0.0,
                        "bracket_max": np.nan,
                    }
                )
            else:
                sorted_b = sorted(raw_list, key=lambda x: x[0])
                if sorted_b[0][0] > 0.0:
                    sorted_b = [(0.0, 0.0)] + sorted_b

                for idx, (b_min, rate) in enumerate(sorted_b):
                    b_max = sorted_b[idx + 1][0] if idx + 1 < len(sorted_b) else np.nan
                    state_bracket_rows.append(
                        {
                            "state": blk["state"],
                            "state_full": blk["state_full"],
                            "filing_status": filing_status,
                            "bracket_order": idx + 1,
                            "rate": round(rate, 6),
                            "rate_pct": round(rate * 100.0, 4),
                            "bracket_min": float(b_min),
                            "bracket_max": float(b_max) if pd.notna(b_max) else np.nan,
                        }
                    )

    federal_brackets_spec: dict[str, list[tuple[float, float | None, float]]] = {
        "single": [
            (0.0, 12_400.0, 0.10),
            (12_400.0, 50_400.0, 0.12),
            (50_400.0, 105_700.0, 0.22),
            (105_700.0, 201_775.0, 0.24),
            (201_775.0, 256_225.0, 0.32),
            (256_225.0, 640_600.0, 0.35),
            (640_600.0, None, 0.37),
        ],
        "married_joint": [
            (0.0, 24_800.0, 0.10),
            (24_800.0, 100_800.0, 0.12),
            (100_800.0, 211_400.0, 0.22),
            (211_400.0, 403_550.0, 0.24),
            (403_550.0, 512_450.0, 0.32),
            (512_450.0, 768_700.0, 0.35),
            (768_700.0, None, 0.37),
        ],
    }

    federal_bracket_rows: list[dict] = []
    for filing_status, tiers in federal_brackets_spec.items():
        for idx, (b_min, b_max, rate) in enumerate(tiers, start=1):
            federal_bracket_rows.append(
                {
                    "tax_year": tax_year,
                    "filing_status": filing_status,
                    "bracket_order": idx,
                    "rate": rate,
                    "rate_pct": round(rate * 100.0, 4),
                    "bracket_min": float(b_min),
                    "bracket_max": float(b_max) if b_max is not None else np.nan,
                }
            )

    federal_deduction_rows = [
        {"tax_year": tax_year, "filing_status": "single", "standard_deduction": 16_100.0},
        {"tax_year": tax_year, "filing_status": "married_joint", "standard_deduction": 32_200.0},
    ]

    return (
        pd.DataFrame(state_bracket_rows),
        pd.DataFrame(state_deduction_rows),
        pd.DataFrame(federal_bracket_rows),
        pd.DataFrame(federal_deduction_rows),
    )