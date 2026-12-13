import re
import sqlite3
import tomllib
from pathlib import Path
import pandas as pd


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
        """Construct the matching table name in city_data.db (e.g., albuquerque_nm_394312)."""
        clean_city = re.sub(r"[^a-z0-9]+", "_", city.lower()).strip("_")
        clean_state = re.sub(r"[^a-z0-9]+", "_", state.lower()).strip("_")
        return f"{clean_city}_{clean_state}_{region_id}"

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