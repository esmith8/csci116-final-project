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


def load_config(config_path: str = "config_template.toml") -> dict:
    with open(Path(config_path), "rb") as f:
        return tomllib.load(f)


class HousingRepository:
    def __init__(self, config_path: str = "config_template.toml"):
        cfg = load_config(config_path)
        self.forecast_date: str = cfg["CONSTANTS"]["forecast_date"]
        self.housing_db: str = cfg["DATABASE"]["database_path"]
        self.city_db: str = cfg["DATABASE"]["city_database_path"]
        self.predictions_db: str = cfg["DATABASE"]["prediction_database_path"]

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