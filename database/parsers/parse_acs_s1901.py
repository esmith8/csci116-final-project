"""Generated using Gemini Hydrogen 4.0 - Parse American Community Survey (ACS) S1901 income estimate CSV files."""

from pathlib import Path
import re
import pandas as pd


def parse_acs_s1901(acs_s1901_path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse ACS S1901 data CSV into (data_df, metadata_df)."""

    def _build_clean_column_name(var_code: str, description: str) -> str:
        """Convert Census S1901 descriptive labels into clean snake_case column names."""
        if var_code == "GEO_ID":
            return "geo_id"
        if var_code == "NAME":
            return "name"

        parts = [p.strip() for p in str(description).split("!!")]
        head = parts[0].lower()
        if head == "estimate":
            suffix = "_est"
            body_parts = parts[1:]
        elif head == "margin of error":
            suffix = "_moe"
            body_parts = parts[1:]
        else:
            suffix = ""
            body_parts = parts

        # Remove redundant "Total" segment before income bracket labels
        if len(body_parts) >= 3 and body_parts[1].lower() == "total":
            body_parts = [body_parts[0]] + body_parts[2:]

        slug = "_".join(body_parts).lower()
        slug = slug.replace("$", "").replace(",", "")
        slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
        return f"{slug}{suffix}"

    def _parse_census_numeric(series: pd.Series) -> pd.Series:
        """Coerce numeric strings while turning Census suppression tokens ('(X)', 'N', '-') into NaN."""
        cleaned = (
            series.astype(str)
            .str.strip()
            .str.replace(",", "", regex=False)
            .str.rstrip("+-")
        )
        return pd.to_numeric(cleaned, errors="coerce")

    raw_df = pd.read_csv(acs_s1901_path, dtype=str, encoding="utf-8-sig")

    # Drop trailing empty column produced by trailing commas in Census CSV exports
    raw_df = raw_df.loc[:, ~raw_df.columns.str.startswith("Unnamed:")].copy()

    # Row 0 holds the human-readable Census labels ("Geography", "Estimate!!Households!!Total", ...)
    descriptions = raw_df.iloc[0]
    df = raw_df.iloc[1:].copy().reset_index(drop=True)

    rename_map: dict[str, str] = {}
    metadata_rows: list[dict[str, str]] = []
    for col in df.columns:
        desc = str(descriptions[col]).strip()
        clean_col = _build_clean_column_name(col, desc)
        rename_map[col] = clean_col
        metadata_rows.append(
            {
                "variable_code": col,
                "column_name": clean_col,
                "description": desc,
            }
        )

    df = df.rename(columns=rename_map)
    df["geo_id"] = df["geo_id"].str.strip()
    df["name"] = df["name"].str.strip()

    # Last 5 digits/characters of GEO_ID (e.g., '10180' for CBSAs, '0US01' for states)
    df.insert(0, "area_fips_code", df["geo_id"].str[-5:])

    id_cols = ["area_fips_code", "geo_id", "name"]
    for col in df.columns:
        if col not in id_cols:
            df[col] = _parse_census_numeric(df[col])

    metadata_df = pd.DataFrame(metadata_rows)
    return df, metadata_df