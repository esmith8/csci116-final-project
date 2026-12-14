import re
import sqlite3
import tomllib
from pathlib import Path
import pandas as pd


ALLOWED_DEPENDENT_VARIABLES: set[str] = {
    "condo_co_op_home_price",
    "single_family_home_price",
    "single_family_rental_price",
    "multifamily_rental_price",
}

MODEL_TYPE_ORDER: list[str] = [
    "Regression with ARIMA",
    "ARIMA",
    "State Space Model - Level",
    "State Space Model - Trend",
    "Dynamic Factor Model",
    "Neural Network Autoregressive",
    "VAR",
]

PREDICTOR_CONSOLIDATION_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("PCE (Personal Consumption Expenditures)", ("pce",)),
    ("Employment and Wages", ("qcew", "job openings", "employees", "employment", "unemployment")),
    ("RPP (Regional Price Parities)", ("rpp",)),
    ("Electricity (Sales + Prices)", ("electricity",)),
    ("Airport", ("airport",)),
    ("Traffic", ("auto", "commuter", "commuters", "street", "congestion", "travel time index", "fuel", "freeway", "miles", "gasoline")),
    ("Housing / Rental", ("bps", "nahb", "housing", "home", "homeownership", "rental", "hmi", "mortgage", "homeowner")),
    ("Resident Population", ("resident population",)),
    ("Crime", ("crime",)),
    ("Taxes", ("taxes",)),
    ("GDP", ("gdp", "gross domestic product")),
    ("National Park Visits", ("total visits",)),
]

COMPILED_CONSOLIDATION_RULES: list[tuple[str, tuple[re.Pattern[str], ...]]] = [
    (
        category_label,
        tuple(re.compile(rf"\b{re.escape(kw.lower())}\b") for kw in keywords),
    )
    for category_label, keywords in PREDICTOR_CONSOLIDATION_RULES
]

ARMA_COEFF_PATTERN = re.compile(r"(?:sma|ma|sar|ar)\d+", re.IGNORECASE)


def load_config(config_path: str = "config_template.toml") -> dict:
    with open(Path(config_path), "rb") as f:
        return tomllib.load(f)


def classify_model_type(model_str: str) -> str:
    """Map raw model string from best_models into one of the seven canonical model families."""
    m = str(model_str).lower()
    if "regression with arima" in m:
        return "Regression with ARIMA"
    if "arima" in m and "regression" not in m:
        return "ARIMA"
    if "state space model (structts) - level" in m:
        return "State Space Model - Level"
    if "state space model (structts) - trend" in m:
        return "State Space Model - Trend"
    if "dfm" in m:
        return "Dynamic Factor Model"
    if "nnetar" in m:
        return "Neural Network Autoregressive"
    if "var" in m and "dfm" not in m:
        return "VAR"
    return str(model_str)


def parse_predictor_string(raw_name: str, fred_lookup: dict[str, str]) -> tuple[str, int | None, str]:
    """Parse raw predictor/coefficient identifier into (Display Name, Lag, Transformation)."""
    lag_match = re.search(r"_lag(\d+)", raw_name)
    lag_val = int(lag_match.group(1)) if lag_match else None

    if "_first_difference" in raw_name:
        transformation = "First Difference"
    elif "_growth_rate" in raw_name:
        transformation = "Growth Rate"
    else:
        transformation = ""

    first_token = raw_name.split("_", 1)[0]
    if first_token in fred_lookup:
        display_name = str(fred_lookup[first_token])
    else:
        cleaned = re.sub(r"_lag\d+", "", raw_name)
        cleaned = cleaned.replace("_first_difference", "").replace("_growth_rate", "")

        # Apply variable-table delimiter and acronym replacements
        cleaned = cleaned.replace("_sa_", " ")
        cleaned = re.sub(r"_sa$", " ", cleaned)
        cleaned = cleaned.replace("_pit_", " PIT ")
        cleaned = cleaned.replace("_cit_", " CIT ")
        cleaned = cleaned.replace("_gst_", " GST ")
        cleaned = cleaned.replace("UNITS_1_UNIT", "BPS New Privately Owned Housing Units Authorized (1 Unit)")
        cleaned = cleaned.replace("UNITS_5_UNITS", "BPS New Privately Owned Housing Units Authorized (5 Units)")
        cleaned = cleaned.replace(".", " ")
        cleaned = cleaned.replace("_", " ")

        cleaned = re.sub(r"\bpce\b", "PCE", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bhmi\b", "NAHB/Wells Fargo Housing Market Index (HMI)", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\birpd\b", "Implicit Regional Price Deflator", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\brpp\b", "RPP", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bqcew\b", "QCEW", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bnahb\b", "NAHB", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bhmi\b", "HMI", cleaned, flags=re.IGNORECASE)

        words = cleaned.split()
        display_name = " ".join(w[0].upper() + w[1:] if w else "" for w in words)

    return display_name, lag_val, transformation


def get_matching_consolidation_categories(final_name: str) -> list[str]:
    """Return all consolidation categories matching standalone words/phrases in lowercased final_name."""
    lower_name = str(final_name).lower()
    return [
        category_label
        for category_label, patterns in COMPILED_CONSOLIDATION_RULES
        if any(pattern.search(lower_name) for pattern in patterns)
    ]


class HousingRepository:
    def __init__(self, config_path: str = "config_template.toml"):
        cfg = load_config(config_path)
        self.forecast_date: str = cfg["CONSTANTS"]["forecast_date"]
        self.housing_db: str = cfg["DATABASE"]["database_path"]
        self.city_db: str = cfg["DATABASE"]["city_database_path"]
        self.predictions_db: str = cfg["DATABASE"]["prediction_database_path"]
        self._fred_lookup: dict[str, str] | None = None

    def get_fred_lookup(self) -> dict[str, str]:
        """Load and cache fred_code -> title mappings from fred_info in housing_data.db."""
        if self._fred_lookup is None:
            query = "SELECT fred_code, title FROM fred_info"
            with sqlite3.connect(self.housing_db) as conn:
                df = pd.read_sql_query(query, conn)
            self._fred_lookup = dict(zip(df["fred_code"].astype(str), df["title"].astype(str)))
        return self._fred_lookup

    def get_metro_mappings(self) -> pd.DataFrame:
        """Load city, state, and region_id mappings from housing_data.db."""
        query = """
            SELECT city, state, state_full, region_id
            FROM metro_mappings
            ORDER BY city ASC, state ASC
        """
        with sqlite3.connect(self.housing_db) as conn:
            df = pd.read_sql_query(query, conn)
        df["region_id"] = df["region_id"].astype(int)
        df["label"] = df["city"] + ", " + df["state"]
        return df

    @staticmethod
    def build_city_table_name(city: str, state: str, region_id: int) -> str:
        """Construct the expected table name in city_data.db (e.g., albuquerque_nm_394312)."""
        clean_city = re.sub(r"[^a-z0-9]+", "_", city.lower()).strip("_")
        clean_state = re.sub(r"[^a-z0-9]+", "_", state.lower()).strip("_")
        return f"{clean_city}_{clean_state}_{region_id}"

    def resolve_city_table_name(self, region_id: int) -> str | None:
        """Find the table in city_data.db ending with _{region_id}."""
        suffix_pattern = f"%_{int(region_id)}"
        query = """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name LIKE ?
            LIMIT 1
        """
        with sqlite3.connect(self.city_db) as conn:
            cur = conn.execute(query, (suffix_pattern,))
            row = cur.fetchone()

        if row is None:
            return None

        table_name = str(row[0])
        if not re.fullmatch(r"[A-Za-z0-9_]+", table_name):
            raise ValueError(f"Unsafe table identifier encountered: {table_name}")
        return table_name

    def get_available_historical_count(self, region_id: int, dependent_variable: str) -> int:
        """Return total non-NA quarterly observations prior to forecast_date in city_data.db."""
        if dependent_variable not in ALLOWED_DEPENDENT_VARIABLES:
            raise ValueError(f"Unsupported dependent_variable: {dependent_variable}")

        table_name = self.resolve_city_table_name(region_id)
        if table_name is None:
            return 0

        query = f"""
            SELECT COUNT(*)
            FROM "{table_name}"
            WHERE "{dependent_variable}" IS NOT NULL
              AND date < ?
        """
        with sqlite3.connect(self.city_db) as conn:
            cur = conn.execute(query, (self.forecast_date,))
            row = cur.fetchone()

        return int(row[0]) if row is not None else 0

    def get_historical_observations(
        self,
        region_id: int,
        dependent_variable: str,
        limit: int = 8,
    ) -> pd.DataFrame:
        """Fetch the most recent N non-NA quarterly observations prior to forecast_date."""
        if dependent_variable not in ALLOWED_DEPENDENT_VARIABLES:
            raise ValueError(f"Unsupported dependent_variable: {dependent_variable}")

        if int(limit) <= 0:
            return pd.DataFrame(columns=["date", "value", "dt", "quarter"])

        table_name = self.resolve_city_table_name(region_id)
        if table_name is None:
            return pd.DataFrame(columns=["date", "value", "dt", "quarter"])

        query = f"""
            SELECT date, "{dependent_variable}" AS value
            FROM "{table_name}"
            WHERE "{dependent_variable}" IS NOT NULL
              AND date < ?
            ORDER BY date DESC
            LIMIT ?
        """
        with sqlite3.connect(self.city_db) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=(self.forecast_date, int(limit)),
            )

        if df.empty:
            return df

        df["dt"] = pd.to_datetime(df["date"])
        df = df.sort_values("dt").reset_index(drop=True)
        df["quarter"] = df["dt"].apply(lambda d: f"{d.year} Q{d.quarter}")
        return df

    def get_insufficient_data_count(self, region_id: int, dependent_variable: str) -> int | None:
        """Return number_of_observations if (region_id, dependent_variable) is in insufficient_data."""
        query = """
            SELECT number_of_observations
            FROM insufficient_data
            WHERE region_id = ?
              AND dependent_variable = ?
            LIMIT 1
        """
        with sqlite3.connect(self.predictions_db) as conn:
            cur = conn.execute(query, (int(region_id), dependent_variable))
            row = cur.fetchone()
        return int(row[0]) if row is not None else None

    def get_best_model(self, region_id: int, dependent_variable: str) -> str | None:
        """Fetch the winning model name from best_models for a given region_id and variable."""
        query = """
            SELECT model
            FROM best_models
            WHERE region_id = ?
              AND dependent_variable = ?
            LIMIT 1
        """
        with sqlite3.connect(self.predictions_db) as conn:
            cur = conn.execute(query, (int(region_id), dependent_variable))
            row = cur.fetchone()
        return str(row[0]) if row is not None else None
    
    def get_state_property_tax(self, state: str) -> dict | None:
        """Fetch property_tax_city and property_tax_rate_percent_2025 by state from housing_data.db."""
        query = """
            SELECT state, property_tax_city, property_tax_rate_percent_2025
            FROM state_mappings
            WHERE UPPER(TRIM(state)) = UPPER(TRIM(?))
            LIMIT 1
        """
        with sqlite3.connect(self.housing_db) as conn:
            cur = conn.execute(query, (str(state),))
            row = cur.fetchone()

        if row is None:
            return None

        return {
            "state": str(row[0]),
            "property_tax_city": str(row[1]),
            "property_tax_rate_percent_2025": float(row[2]),
        }

    def get_latest_mortgage_rate(self) -> dict | None:
        """Fetch the most recent MORTGAGE30US value and quarter label from fred_data in housing_data.db."""
        query = """
            SELECT date, value
            FROM fred_data
            WHERE series_code = 'MORTGAGE30US'
              AND value IS NOT NULL
        """
        with sqlite3.connect(self.housing_db) as conn:
            df = pd.read_sql_query(query, conn)

        if df.empty:
            return None

        df["dt"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values(["dt", "date"], ascending=[False, False]).reset_index(drop=True)
        latest = df.iloc[0]
        dt = latest["dt"]
        quarter_label = f"{dt.year} Q{dt.quarter}" if pd.notna(dt) else str(latest["date"])[:10]
        return {
            "rate_percent": float(latest["value"]),
            "date": quarter_label,
        }

    def get_best_model_predictions(
        self,
        region_id: int,
        dependent_variable: str,
    ) -> tuple[str | None, pd.DataFrame]:
        """Return (best_model, 4-quarter forecast DataFrame) for a metro and dependent variable."""
        best_model = self.get_best_model(region_id, dependent_variable)
        if best_model is None:
            return None, pd.DataFrame()

        pred_df = self.get_predictions(region_id, dependent_variable)
        if pred_df.empty:
            return best_model, pred_df

        best_preds = (
            pred_df[pred_df["model"] == best_model]
            .sort_values("dt")
            .head(4)
            .reset_index(drop=True)
        )
        return best_model, best_preds

    def get_predictions(self, region_id: int, dependent_variable: str) -> pd.DataFrame:
        """Fetch forecasts >= forecast_date and format timestamps into 'YYYY Q#' labels."""
        query = """
            SELECT date, predicted_value, dependent_variable, model, region_id
            FROM predictions
            WHERE region_id = ?
              AND dependent_variable = ?
            ORDER BY date ASC, model ASC
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=(int(region_id), dependent_variable),
            )

        if df.empty:
            return df

        df["dt"] = pd.to_datetime(df["date"])
        cutoff_dt = pd.to_datetime(self.forecast_date)
        df = df[df["dt"] >= cutoff_dt].copy()

        df["quarter"] = df["dt"].apply(lambda d: f"{d.year} Q{d.quarter}")
        df = df.sort_values(["dt", "model"]).reset_index(drop=True)
        return df

    def get_metrics(self, region_id: int, dependent_variable: str) -> pd.DataFrame:
        """Fetch model evaluation metrics for a given region_id and variable."""
        query = """
            SELECT model, rmse, mae, msle, smape, mase
            FROM performance_metrics
            WHERE region_id = ?
              AND dependent_variable = ?
            ORDER BY rmse ASC
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=(int(region_id), dependent_variable),
            )
        return df

    def get_xreg_coefficients(
        self,
        region_id: int,
        dependent_variable: str,
        model: str,
    ) -> list[dict]:
        """Fetch and parse Regression with ARIMA errors coefficients, excluding AR/MA/SAR/SMA terms."""
        query = """
            SELECT coefficient, coefficient_value, std_error
            FROM xreg_arima_coefficients
            WHERE region_id = ?
              AND dependent_variable = ?
              AND model = ?
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=(int(region_id), dependent_variable, model),
            )

        if df.empty:
            return []

        fred_lookup = self.get_fred_lookup()
        rows: list[dict] = []
        for idx, r in df.iterrows():
            raw_coeff = str(r["coefficient"])
            if ARMA_COEFF_PATTERN.search(raw_coeff):
                continue
            display_name, lag_val, transformation = parse_predictor_string(raw_coeff, fred_lookup)
            rows.append(
                {
                    "_row_id": f"xreg_{idx}",
                    "coefficient": display_name,
                    "coefficient_value": round(float(r["coefficient_value"]), 6),
                    "std_error": round(float(r["std_error"]), 6),
                    "lags": lag_val,
                    "transformation": transformation,
                }
            )
        return rows

    def get_var_variables(
        self,
        region_id: int,
        dependent_variable: str,
        model: str,
    ) -> list[dict]:
        """Fetch and parse predictor variables for a VAR model."""
        query = """
            SELECT variable
            FROM var_variables
            WHERE region_id = ?
              AND dependent_variable = ?
              AND model = ?
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=(int(region_id), dependent_variable, model),
            )

        if df.empty:
            return []

        fred_lookup = self.get_fred_lookup()
        rows: list[dict] = []
        for idx, r in df.iterrows():
            raw_var = str(r["variable"])
            display_name, lag_val, transformation = parse_predictor_string(raw_var, fred_lookup)
            rows.append(
                {
                    "_row_id": f"var_{idx}",
                    "variable": display_name,
                    "lag": lag_val,
                    "transformation": transformation,
                }
            )
        return rows

    def get_important_pc_loadings(
        self,
        region_id: int,
        dependent_variable: str,
        model: str,
    ) -> list[dict]:
        """Fetch and parse DFM / NNETAR principal component loadings sorted by PC asc, |loading| desc."""
        query = """
            SELECT variable, pc, loading
            FROM important_pc_loadings
            WHERE region_id = ?
              AND dependent_variable = ?
              AND model = ?
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=(int(region_id), dependent_variable, model),
            )

        if df.empty:
            return []

        df["pc_num"] = df["pc"].apply(
            lambda val: int(m.group()) if (m := re.search(r"\d+", str(val))) else 9999
        )
        df["abs_loading"] = df["loading"].astype(float).abs()
        df = df.sort_values(["pc_num", "abs_loading"], ascending=[True, False]).reset_index(drop=True)

        fred_lookup = self.get_fred_lookup()
        rows: list[dict] = []
        for idx, r in df.iterrows():
            raw_var = str(r["variable"])
            display_name, lag_val, transformation = parse_predictor_string(raw_var, fred_lookup)
            rows.append(
                {
                    "_row_id": f"pc_{idx}",
                    "variable": display_name,
                    "pc": str(r["pc"]),
                    "loading": round(float(r["loading"]), 6),
                    "lag": lag_val,
                    "transformation": transformation,
                }
            )
        return rows

    def get_best_model_type_counts(self, dependent_variable: str) -> pd.DataFrame:
        """Count winning models by canonical model family for a given dependent_variable."""
        if dependent_variable not in ALLOWED_DEPENDENT_VARIABLES:
            raise ValueError(f"Unsupported dependent_variable: {dependent_variable}")

        query = """
            SELECT model
            FROM best_models
            WHERE dependent_variable = ?
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(query, conn, params=(dependent_variable,))

        counts: dict[str, int] = {label: 0 for label in MODEL_TYPE_ORDER}
        if not df.empty:
            for model_str in df["model"].dropna():
                label = classify_model_type(str(model_str))
                counts[label] = counts.get(label, 0) + 1

        result = pd.DataFrame(
            [{"model_type": k, "count": v} for k, v in counts.items()]
        )
        result = result.sort_values(["count", "model_type"], ascending=[False, True]).reset_index(drop=True)
        return result

    def get_best_model_variable_usage(self, dependent_variable: str) -> pd.DataFrame:
        """Count total predictor appearances across PCs, VAR variables, and XREG ARIMA for winning models."""
        if dependent_variable not in ALLOWED_DEPENDENT_VARIABLES:
            raise ValueError(f"Unsupported dependent_variable: {dependent_variable}")

        with sqlite3.connect(self.predictions_db) as conn:
            best_df = pd.read_sql_query(
                """
                SELECT region_id, dependent_variable, model
                FROM best_models
                WHERE dependent_variable = ?
                """,
                conn,
                params=(dependent_variable,),
            )
            if best_df.empty:
                return pd.DataFrame(columns=["variable", "count", "pc_count", "var_count", "xreg_count"])

            pc_df = pd.read_sql_query(
                """
                SELECT region_id, dependent_variable, model, variable AS raw_var
                FROM important_pc_loadings
                WHERE dependent_variable = ?
                """,
                conn,
                params=(dependent_variable,),
            )
            var_df = pd.read_sql_query(
                """
                SELECT region_id, dependent_variable, model, variable AS raw_var
                FROM var_variables
                WHERE dependent_variable = ?
                """,
                conn,
                params=(dependent_variable,),
            )
            xreg_df = pd.read_sql_query(
                """
                SELECT region_id, dependent_variable, model, coefficient AS raw_var
                FROM xreg_arima_coefficients
                WHERE dependent_variable = ?
                """,
                conn,
                params=(dependent_variable,),
            )

        best_df["region_id"] = best_df["region_id"].astype(int)
        for tbl in (pc_df, var_df, xreg_df):
            if not tbl.empty:
                tbl["region_id"] = tbl["region_id"].astype(int)

        if not xreg_df.empty:
            xreg_df = xreg_df[
                ~xreg_df["raw_var"].astype(str).str.contains(ARMA_COEFF_PATTERN)
                & (xreg_df["raw_var"].astype(str).str.lower() != "drift")
            ].copy()

        # Partition best models by canonical family so DFM models only count under PCs (never VAR)
        best_model_family = best_df["model"].astype(str).apply(classify_model_type)
        best_pc_models = best_df[
            best_model_family.isin({"Dynamic Factor Model", "Neural Network Autoregressive"})
        ]
        best_var_models = best_df[best_model_family == "VAR"]
        best_xreg_models = best_df[best_model_family == "Regression with ARIMA"]

        join_keys = ["region_id", "dependent_variable", "model"]
        matched_pc = pd.merge(best_pc_models, pc_df, on=join_keys, how="inner")
        matched_var = pd.merge(best_var_models, var_df, on=join_keys, how="inner")
        matched_xreg = pd.merge(best_xreg_models, xreg_df, on=join_keys, how="inner")

        matched_pc["source"] = "PC"
        matched_var["source"] = "VAR"
        matched_xreg["source"] = "XREG"

        combined = pd.concat([matched_pc, matched_var, matched_xreg], ignore_index=True)
        if combined.empty:
            return pd.DataFrame(columns=["variable", "count", "pc_count", "var_count", "xreg_count"])

        fred_lookup = self.get_fred_lookup()
        combined["variable"] = combined["raw_var"].astype(str).apply(
            lambda raw: parse_predictor_string(raw, fred_lookup)[0]
        )

        grouped = (
            combined.groupby("variable", as_index=False)
            .agg(
                count=("variable", "size"),
                pc_count=("source", lambda s: int((s == "PC").sum())),
                var_count=("source", lambda s: int((s == "VAR").sum())),
                xreg_count=("source", lambda s: int((s == "XREG").sum())),
            )
            .sort_values(["count", "variable"], ascending=[False, True])
            .reset_index(drop=True)
        )
        return grouped

    def get_consolidated_best_model_variable_usage(
        self,
        dependent_variable: str,
    ) -> tuple[pd.DataFrame, list[tuple[str, list[str]]]]:
        """Aggregate predictor appearances into thematic groups; return (df, multi_category_matches)."""
        raw_df = self.get_best_model_variable_usage(dependent_variable)
        if raw_df.empty:
            return raw_df, []

        expanded_rows: list[dict] = []
        multi_category_matches: list[tuple[str, list[str]]] = []

        for _, row in raw_df.iterrows():
            var_name = str(row["variable"])
            matched_categories = get_matching_consolidation_categories(var_name)
            if len(matched_categories) > 1:
                multi_category_matches.append((var_name, matched_categories))

            targets = matched_categories if matched_categories else [var_name]
            for target_label in targets:
                expanded_rows.append(
                    {
                        "variable": target_label,
                        "count": int(row["count"]),
                        "pc_count": int(row["pc_count"]),
                        "var_count": int(row["var_count"]),
                        "xreg_count": int(row["xreg_count"]),
                    }
                )

        consolidated_df = (
            pd.DataFrame(expanded_rows)
            .groupby("variable", as_index=False)
            .agg(
                count=("count", "sum"),
                pc_count=("pc_count", "sum"),
                var_count=("var_count", "sum"),
                xreg_count=("xreg_count", "sum"),
            )
            .sort_values(["count", "variable"], ascending=[False, True])
            .reset_index(drop=True)
        )
        multi_category_matches.sort(key=lambda item: item[0])
        return consolidated_df, multi_category_matches