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

ARMA_COEFF_PATTERN = re.compile(r"(?:sma|ma|sar|ar)\d+", re.IGNORECASE)


def load_config(config_path: str = "config_template.toml") -> dict:
    with open(Path(config_path), "rb") as f:
        return tomllib.load(f)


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
        words = cleaned.replace("_", " ").split()
        display_name = " ".join(w[0].upper() + w[1:] if w else "" for w in words)

    return display_name, lag_val, transformation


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