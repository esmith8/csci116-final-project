#############################################################
# This script was prompt engineered using Gemini Hydrogen 4.0
#############################################################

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
    ("Employment and Wages", ("qcew", "job openings", "employees", "employment", "unemployment", "real disposable personal income")),
    ("RPP (Regional Price Parities)", ("rpp", "implicit regional price deflator")),
    ("Electricity (Sales + Prices)", ("electricity",)),
    ("Airport", ("airport",)),
    ("Traffic", ("auto", "commuter", "commuters", "street", "congestion", "travel time index", "fuel", "freeway", "miles", "gasoline")),
    ("Housing / Rental", ("bps", "nahb", "housing", "home", "homeownership", "rental", "hmi", "mortgage", "homeowner")),
    ("Resident Population", ("resident population",)),
    ("Crime", ("crime",)),
    ("Taxes", ("taxes",)),
    ("GDP", ("gdp", "gross domestic product")),
    ("National Park Visits", ("total visits",)),
    ("Consumer / Producer Price Indexes", ("price index", "copper", "lumber")),
]

COMPILED_CONSOLIDATION_RULES: list[tuple[str, tuple[re.Pattern[str], ...]]] = [
    (
        category_label,
        tuple(re.compile(rf"\b{re.escape(kw.lower())}\b") for kw in keywords),
    )
    for category_label, keywords in PREDICTOR_CONSOLIDATION_RULES
]

ARMA_COEFF_PATTERN = re.compile(r"(?:sma|ma|sar|ar)\d+", re.IGNORECASE)

ALLOWED_FILING_STATUSES: set[str] = {"single", "married_joint"}

# 2026 FICA Employee Payroll Tax Rates & Thresholds (update here when tax laws change)
FICA_SOCIAL_SECURITY_RATE: float = 0.062
FICA_SOCIAL_SECURITY_WAGE_CAP: float = 184_500.0
FICA_MEDICARE_RATE: float = 0.0145
FICA_ADDITIONAL_MEDICARE_RATE: float = 0.009
FICA_ADDITIONAL_MEDICARE_THRESHOLDS: dict[str, float] = {
    "single": 200_000.0,
    "married_joint": 250_000.0,
}


def compute_progressive_tax(
    taxable_income: float,
    brackets: list[tuple[float, float | None, float]],
) -> float:
    """Compute progressive tax across ordered (bracket_min, bracket_max, decimal_rate) tiers."""
    if taxable_income <= 0.0:
        return 0.0
    total_tax = 0.0
    for b_min, b_max, rate in brackets:
        if taxable_income <= b_min:
            break
        upper = taxable_income if b_max is None else min(taxable_income, b_max)
        if upper > b_min:
            total_tax += (upper - b_min) * rate
    return total_tax


def compute_fica_tax(
    annual_pre_tax_income: float,
    filing_status: str = "single",
    ss_rate: float = FICA_SOCIAL_SECURITY_RATE,
    ss_wage_cap: float = FICA_SOCIAL_SECURITY_WAGE_CAP,
    medicare_rate: float = FICA_MEDICARE_RATE,
    addl_medicare_rate: float = FICA_ADDITIONAL_MEDICARE_RATE,
    addl_medicare_thresholds: dict[str, float] = FICA_ADDITIONAL_MEDICARE_THRESHOLDS,
) -> tuple[float, float, float]:
    """Return (total_fica_tax, social_security_tax, medicare_total_tax) for annual wage income."""
    if annual_pre_tax_income <= 0.0:
        return 0.0, 0.0, 0.0

    fs = str(filing_status).strip().lower()
    if fs not in addl_medicare_thresholds:
        raise ValueError(f"Unsupported filing_status for FICA: {filing_status}")

    # Social Security (OASDI) applies up to the per-individual statutory wage cap
    social_security_tax = min(annual_pre_tax_income, ss_wage_cap) * ss_rate

    # Medicare applies to all wages (1.45%) plus Additional Medicare (0.9%) above filing-status threshold
    base_medicare_tax = annual_pre_tax_income * medicare_rate
    addl_medicare_threshold = addl_medicare_thresholds[fs]
    addl_medicare_tax = (
        max(0.0, annual_pre_tax_income - addl_medicare_threshold) * addl_medicare_rate
    )
    medicare_total_tax = base_medicare_tax + addl_medicare_tax

    total_fica_tax = social_security_tax + medicare_total_tax
    return total_fica_tax, social_security_tax, medicare_total_tax


def calculate_annual_after_tax_income(
    annual_pre_tax_income: float,
    fed_std_deduction: float,
    fed_brackets: list[tuple[float, float | None, float]],
    state_std_deduction: float,
    state_brackets: list[tuple[float, float | None, float]],
    filing_status: str = "single",
) -> tuple[float, float, float, float]:
    """Return (annual_after_tax_income, annual_federal_tax, annual_state_tax, annual_fica_tax)."""
    if annual_pre_tax_income <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    fed_taxable = max(0.0, annual_pre_tax_income - fed_std_deduction)
    state_taxable = max(0.0, annual_pre_tax_income - state_std_deduction)
    fed_tax = compute_progressive_tax(fed_taxable, fed_brackets)
    state_tax = compute_progressive_tax(state_taxable, state_brackets)
    fica_tax, _, _ = compute_fica_tax(annual_pre_tax_income, filing_status=filing_status)
    after_tax = annual_pre_tax_income - fed_tax - state_tax - fica_tax
    return after_tax, fed_tax, state_tax, fica_tax


def estimate_annual_pre_tax_income(
    target_annual_after_tax_income: float,
    fed_std_deduction: float,
    fed_brackets: list[tuple[float, float | None, float]],
    state_std_deduction: float,
    state_brackets: list[tuple[float, float | None, float]],
    filing_status: str = "single",
    tol: float = 1e-6,
) -> float:
    """Solve A(G) = target_annual_after_tax_income for annual pre-tax gross income G (incl. FICA)."""
    if target_annual_after_tax_income <= 0.0:
        return 0.0

    max_fed_rate = max((r for _, _, r in fed_brackets), default=0.37)
    max_state_rate = max((r for _, _, r in state_brackets), default=0.0)
    max_fica_rate = (
        FICA_SOCIAL_SECURITY_RATE
        + FICA_MEDICARE_RATE
        + FICA_ADDITIONAL_MEDICARE_RATE
    )
    min_keep_share = max(0.05, 1.0 - (max_fed_rate + max_state_rate + max_fica_rate))

    low = float(target_annual_after_tax_income)
    high = (
        float(target_annual_after_tax_income) / min_keep_share
        + fed_std_deduction
        + state_std_deduction
        + 1000.0
    )

    while (
        calculate_annual_after_tax_income(
            high,
            fed_std_deduction,
            fed_brackets,
            state_std_deduction,
            state_brackets,
            filing_status=filing_status,
        )[0]
        < target_annual_after_tax_income
    ):
        high *= 2.0

    for _ in range(80):
        mid = 0.5 * (low + high)
        after_tax_mid, _, _, _ = calculate_annual_after_tax_income(
            mid,
            fed_std_deduction,
            fed_brackets,
            state_std_deduction,
            state_brackets,
            filing_status=filing_status,
        )
        if abs(after_tax_mid - target_annual_after_tax_income) <= tol:
            return mid
        if after_tax_mid < target_annual_after_tax_income:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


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

def format_lag_quarters(lag: int | float | None) -> str:
    """Format lag in quarters as '1 Qtr' or 'X Qtrs', leaving 0 or NA blank."""
    if lag is None or pd.isna(lag):
        return ""
    lag_int = int(lag)
    if lag_int == 0:
        return ""
    if lag_int == 1:
        return "1 Qtr"
    return f"{lag_int} Qtrs"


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
        self._tax_cache: dict | None = None
        self._acs_median_income_cache: dict[int, dict] | None = None

    def get_fred_lookup(self) -> dict[str, str]:
        """Load and cache fred_code -> title mappings from fred_info in housing_data.db."""
        if self._fred_lookup is None:
            query = "SELECT fred_code, title FROM fred_info"
            with sqlite3.connect(self.housing_db) as conn:
                df = pd.read_sql_query(query, conn)
            self._fred_lookup = dict(zip(df["fred_code"].astype(str), df["title"].astype(str)))
        return self._fred_lookup
    
    def get_fred_series(self) -> list[tuple[str, str]]:
        """Load all non-empty (title, fred_code) pairs from fred_info, sorted alphabetically by title."""
        query = """
            SELECT fred_code, title
            FROM fred_info
            WHERE fred_code IS NOT NULL
              AND title IS NOT NULL
              AND TRIM(fred_code) != ''
              AND TRIM(title) != ''
        """
        with sqlite3.connect(self.housing_db) as conn:
            df = pd.read_sql_query(query, conn)

        if df.empty:
            return []

        series = [
            (str(title).strip(), str(code).strip())
            for code, title in zip(df["fred_code"], df["title"])
        ]
        series.sort(key=lambda item: (item[0].lower(), item[1].lower()))
        return series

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
    
    def _load_tax_tables(self) -> dict | None:
        """Load and cache federal and state income tax brackets and standard deductions."""
        if self._tax_cache is not None:
            return self._tax_cache

        try:
            with sqlite3.connect(self.housing_db) as conn:
                fed_br_df = pd.read_sql_query(
                    """
                    SELECT filing_status, bracket_order, rate, bracket_min, bracket_max
                    FROM federal_income_tax_brackets
                    ORDER BY filing_status ASC, bracket_order ASC
                    """,
                    conn,
                )
                fed_ded_df = pd.read_sql_query(
                    """
                    SELECT filing_status, standard_deduction
                    FROM federal_standard_deductions
                    """,
                    conn,
                )
                st_br_df = pd.read_sql_query(
                    """
                    SELECT UPPER(TRIM(state)) AS state, filing_status, bracket_order,
                           rate, bracket_min, bracket_max
                    FROM state_income_tax_brackets
                    ORDER BY state ASC, filing_status ASC, bracket_order ASC
                    """,
                    conn,
                )
                st_ded_df = pd.read_sql_query(
                    """
                    SELECT UPPER(TRIM(state)) AS state, state_full, filing_status,
                           tax_type, standard_deduction
                    FROM state_income_tax_deductions
                    """,
                    conn,
                )
        except Exception:
            return None

        def _to_tiers(df: pd.DataFrame) -> list[tuple[float, float | None, float]]:
            return [
                (
                    float(r["bracket_min"]),
                    None if pd.isna(r["bracket_max"]) else float(r["bracket_max"]),
                    float(r["rate"]),
                )
                for _, r in df.iterrows()
            ]

        fed_brackets: dict[str, list[tuple[float, float | None, float]]] = {}
        for fs, grp in fed_br_df.groupby("filing_status"):
            fed_brackets[str(fs)] = _to_tiers(grp)

        fed_deductions: dict[str, float] = dict(
            zip(
                fed_ded_df["filing_status"].astype(str),
                fed_ded_df["standard_deduction"].astype(float),
            )
        )

        state_brackets: dict[tuple[str, str], list[tuple[float, float | None, float]]] = {}
        for (st, fs), grp in st_br_df.groupby(["state", "filing_status"]):
            state_brackets[(str(st), str(fs))] = _to_tiers(grp)

        state_deductions: dict[tuple[str, str], dict] = {}
        for _, r in st_ded_df.iterrows():
            state_deductions[(str(r["state"]), str(r["filing_status"]))] = {
                "state_full": str(r["state_full"]),
                "tax_type": str(r["tax_type"]),
                "standard_deduction": float(r["standard_deduction"]),
            }

        self._tax_cache = {
            "fed_brackets": fed_brackets,
            "fed_deductions": fed_deductions,
            "state_brackets": state_brackets,
            "state_deductions": state_deductions,
        }
        return self._tax_cache

    def get_tax_schedule(self, state: str, filing_status: str = "single") -> dict | None:
        """Return combined 2026 federal and state tax parameters for (state, filing_status)."""
        fs = str(filing_status).strip().lower()
        if fs not in ALLOWED_FILING_STATUSES:
            raise ValueError(f"Unsupported filing_status: {filing_status}")

        st = str(state).strip().upper()
        cache = self._load_tax_tables()
        if cache is None:
            return None

        fed_tiers = cache["fed_brackets"].get(fs)
        fed_ded = cache["fed_deductions"].get(fs)
        state_tiers = cache["state_brackets"].get((st, fs))
        state_meta = cache["state_deductions"].get((st, fs))

        if fed_tiers is None or fed_ded is None or state_tiers is None or state_meta is None:
            return None

        return {
            "state": st,
            "state_full": state_meta["state_full"],
            "filing_status": fs,
            "tax_type": state_meta["tax_type"],
            "fed_standard_deduction": float(fed_ded),
            "fed_brackets": fed_tiers,
            "state_standard_deduction": float(state_meta["standard_deduction"]),
            "state_brackets": state_tiers,
        }

    def estimate_pre_tax_income(
        self,
        monthly_after_tax_income: float | None,
        state: str,
        filing_status: str = "single",
    ) -> dict | None:
        """Estimate required pre-tax income from monthly after-tax income, state, and filing status."""
        if monthly_after_tax_income is None:
            return None

        schedule = self.get_tax_schedule(state=state, filing_status=filing_status)
        if schedule is None:
            return None

        fs = schedule["filing_status"]
        annual_after_tax = float(monthly_after_tax_income) * 12.0
        annual_pre_tax = estimate_annual_pre_tax_income(
            target_annual_after_tax_income=annual_after_tax,
            fed_std_deduction=schedule["fed_standard_deduction"],
            fed_brackets=schedule["fed_brackets"],
            state_std_deduction=schedule["state_standard_deduction"],
            state_brackets=schedule["state_brackets"],
            filing_status=fs,
        )
        _, annual_fed_tax, annual_state_tax, annual_fica_tax = calculate_annual_after_tax_income(
            annual_pre_tax_income=annual_pre_tax,
            fed_std_deduction=schedule["fed_standard_deduction"],
            fed_brackets=schedule["fed_brackets"],
            state_std_deduction=schedule["state_standard_deduction"],
            state_brackets=schedule["state_brackets"],
            filing_status=fs,
        )
        _, annual_ss_tax, annual_medicare_tax = compute_fica_tax(
            annual_pre_tax_income=annual_pre_tax,
            filing_status=fs,
        )
        total_annual_tax = annual_fed_tax + annual_state_tax + annual_fica_tax
        effective_tax_rate_pct = (
            (total_annual_tax / annual_pre_tax) * 100.0
            if annual_pre_tax > 0.0
            else 0.0
        )

        return {
            "monthly_pre_tax_income": annual_pre_tax / 12.0,
            "annual_pre_tax_income": annual_pre_tax,
            "annual_federal_tax": annual_fed_tax,
            "annual_state_tax": annual_state_tax,
            "annual_fica_tax": annual_fica_tax,
            "annual_social_security_tax": annual_ss_tax,
            "annual_medicare_tax": annual_medicare_tax,
            "effective_tax_rate_pct": effective_tax_rate_pct,
        }
    
    def _load_acs_median_income_cache(self) -> dict[int, dict]:
        """Load and cache 2025 ACS 1-Year Estimates Subject Table S1901 median incomes per region_id."""
        if self._acs_median_income_cache is not None:
            return self._acs_median_income_cache

        with sqlite3.connect(self.housing_db) as conn:
            metros_df = pd.read_sql_query(
                """
                SELECT region_id, city, state, TRIM(CAST(area_fips_code AS TEXT)) AS area_fips_code
                FROM metro_mappings
                WHERE area_fips_code IS NOT NULL
                  AND TRIM(CAST(area_fips_code AS TEXT)) != ''
                """,
                conn,
            )
            acs_df = pd.read_sql_query(
                """
                SELECT TRIM(CAST(area_fips_code AS TEXT)) AS area_fips_code,
                       geo_id,
                       name,
                       households_median_income_dollars_est,
                       married_couple_families_median_income_dollars_est,
                       nonfamily_households_median_income_dollars_est
                FROM acs_s1901
                WHERE area_fips_code IS NOT NULL
                  AND TRIM(CAST(area_fips_code AS TEXT)) != ''
                """,
                conn,
            )

        if metros_df.empty or acs_df.empty:
            self._acs_median_income_cache = {}
            return self._acs_median_income_cache

        metros_df["fips_clean"] = metros_df["area_fips_code"].astype(str).str.strip().str.zfill(5)
        acs_df["fips_clean"] = acs_df["area_fips_code"].astype(str).str.strip().str.zfill(5)
        acs_df = acs_df.drop_duplicates(subset=["fips_clean"], keep="first")

        merged = pd.merge(
            metros_df,
            acs_df,
            on="fips_clean",
            how="inner",
        )

        def _to_float_or_none(val: object) -> float | None:
            if val is None or pd.isna(val):
                return None
            try:
                f_val = float(val)
                return f_val if pd.notna(f_val) else None
            except (TypeError, ValueError):
                return None

        cache: dict[int, dict] = {}
        for _, row in merged.iterrows():
            rid = int(row["region_id"])
            cache[rid] = {
                "region_id": rid,
                "city": str(row["city"]).strip(),
                "state": str(row["state"]).strip(),
                "area_fips_code": str(row["fips_clean"]),
                "geo_id": str(row["geo_id"]).strip() if pd.notna(row["geo_id"]) else "",
                "acs_area_name": str(row["name"]).strip() if pd.notna(row["name"]) else "",
                "source_label": "2025 ACS 1-Year Estimates Subject Table S1901",
                "households_median_income": _to_float_or_none(
                    row["households_median_income_dollars_est"]
                ),
                "married_couple_families_median_income": _to_float_or_none(
                    row["married_couple_families_median_income_dollars_est"]
                ),
                "nonfamily_households_median_income": _to_float_or_none(
                    row["nonfamily_households_median_income_dollars_est"]
                ),
            }

        self._acs_median_income_cache = cache
        return self._acs_median_income_cache

    def get_acs_median_incomes(self, region_id: int) -> dict | None:
        """Return 2025 ACS 1-Year Estimates Subject Table S1901 median incomes matched on area_fips_code."""
        cache = self._load_acs_median_income_cache()
        return cache.get(int(region_id))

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
                    "lags": format_lag_quarters(lag_val),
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
                    "lag": format_lag_quarters(lag_val),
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
                    "lag": format_lag_quarters(lag_val),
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
    
    def get_forecast_quarters(self) -> list[str]:
        """Return ordered distinct forecast quarter labels >= forecast_date."""
        query = """
            SELECT DISTINCT date
            FROM predictions
            WHERE date IS NOT NULL
            ORDER BY date ASC
        """
        with sqlite3.connect(self.predictions_db) as conn:
            df = pd.read_sql_query(query, conn)
        if df.empty:
            return []

        dts = pd.to_datetime(df["date"])
        cutoff_dt = pd.to_datetime(self.forecast_date)
        dts = dts[dts >= cutoff_dt]

        seen: list[str] = []
        for ts in dts:
            q_label = f"{ts.year} Q{ts.quarter}"
            if q_label not in seen:
                seen.append(q_label)
        return seen

    def get_metro_comparison_dataset(self) -> dict:
        """Compute all-metro values, global min/max ranges, ranks/percentiles, and historical series."""
        with sqlite3.connect(self.housing_db) as housing_conn:
            metros_df = pd.read_sql_query(
                """
                SELECT city, state, state_full, region_id, population_fred, area_fips_code, qcew_msa_code
                FROM metro_mappings
                ORDER BY city ASC, state ASC
                """,
                housing_conn,
            )
            ko_df = pd.read_sql_query(
                """
                SELECT LOWER(TRIM(city)) AS city_l,
                       LOWER(TRIM(state)) AS state_l,
                       date,
                       total_crime
                FROM known_offenses
                WHERE total_crime IS NOT NULL
                """,
                housing_conn,
            )
            irpd_df = pd.read_sql_query(
                """
                SELECT TRIM(CAST(msa_code AS TEXT)) AS msa_code,
                       date,
                       value
                FROM irpd
                WHERE value IS NOT NULL
                """,
                housing_conn,
            )
            bps_df = pd.read_sql_query(
                """
                SELECT TRIM(CAST(MSA_CODE AS TEXT)) AS msa_code,
                       date,
                       UNITS_1_UNIT,
                       UNITS_5_UNITS
                FROM bps_housing_permits
                WHERE MSA_CODE IS NOT NULL
                  AND TRIM(CAST(MSA_CODE AS TEXT)) != ''
                  AND (UNITS_1_UNIT IS NOT NULL OR UNITS_5_UNITS IS NOT NULL)
                """,
                housing_conn,
            )

            pop_codes = [
                str(c).strip()
                for c in metros_df["population_fred"].dropna().unique()
                if str(c).strip()
            ]
            if pop_codes:
                placeholders = ",".join(["?"] * len(pop_codes))
                fred_pop_df = pd.read_sql_query(
                    f"""
                    SELECT TRIM(series_code) AS series_code, date, value
                    FROM fred_data
                    WHERE value IS NOT NULL AND TRIM(series_code) IN ({placeholders})
                    """,
                    housing_conn,
                    params=pop_codes,
                )
            else:
                fred_pop_df = pd.DataFrame(columns=["series_code", "date", "value"])

        with sqlite3.connect(self.predictions_db) as pred_conn:
            best_preds_df = pd.read_sql_query(
                """
                SELECT p.region_id, p.dependent_variable, p.date, p.predicted_value
                FROM predictions p
                INNER JOIN best_models bm
                    ON p.region_id = bm.region_id
                   AND p.dependent_variable = bm.dependent_variable
                   AND p.model = bm.model
                WHERE p.predicted_value IS NOT NULL
                """,
                pred_conn,
            )

            insuff_df = pd.read_sql_query(
                "SELECT region_id, dependent_variable FROM insufficient_data",
                pred_conn,
            )

        metros_df["region_id"] = metros_df["region_id"].astype(int)
        metros_df["city_l"] = metros_df["city"].astype(str).str.strip().str.lower()
        metros_df["state_l"] = metros_df["state"].astype(str).str.strip().str.lower()

        # 1. Best-model forecasted prices across all metros (excluding insufficient_data pairs)
        insuff_pairs = set(
            zip(insuff_df["region_id"].astype(int), insuff_df["dependent_variable"].astype(str))
        )
        forecast_lookup: dict[tuple[int, str, str], float] = {}
        forecast_all_entries: dict[tuple[str, str], list[tuple[int, float]]] = {}

        if not best_preds_df.empty:
            best_preds_df["dt"] = pd.to_datetime(best_preds_df["date"])
            cutoff_dt = pd.to_datetime(self.forecast_date)
            best_preds_df = best_preds_df[best_preds_df["dt"] >= cutoff_dt].copy()
            best_preds_df["quarter"] = best_preds_df["dt"].apply(
                lambda ts: f"{ts.year} Q{ts.quarter}"
            )
            for _, row in best_preds_df.iterrows():
                rid = int(row["region_id"])
                dep_var = str(row["dependent_variable"])
                if (rid, dep_var) in insuff_pairs:
                    continue
                q_str = str(row["quarter"])
                val = float(row["predicted_value"])
                forecast_lookup[(rid, dep_var, q_str)] = val
                forecast_all_entries.setdefault((dep_var, q_str), []).append((rid, val))

        # 2. Total Population & Total Crime per 100,000 (4 complete quarters; population * 1,000)
        pop_by_series_year: dict[tuple[str, int], float] = {}
        if not fred_pop_df.empty:
            fred_pop_df["dt"] = pd.to_datetime(fred_pop_df["date"])
            fred_pop_df["year"] = fred_pop_df["dt"].dt.year
            fred_pop_df = fred_pop_df.sort_values("dt")
            for _, row in fred_pop_df.iterrows():
                s_code = str(row["series_code"])
                yr = int(row["year"])
                val = float(row["value"])
                pop_by_series_year[(s_code, yr)] = val

        pop_series_by_code: dict[str, list[tuple[int, float]]] = {}
        for (s_code, yr), pop_thousands in sorted(pop_by_series_year.items()):
            if pop_thousands is not None and pop_thousands > 0:
                pop_series_by_code.setdefault(s_code, []).append(
                    (yr, pop_thousands * 1000.0)
                )

        # 3. IRPD (Q1 annual values, U.S. 2017 = 100, including U.S. Index msa_code = '00000')
        irpd_series_by_msa: dict[str, list[tuple[int, float]]] = {}
        if not irpd_df.empty:
            irpd_df["msa_clean"] = irpd_df["msa_code"].astype(str).str.strip().str.zfill(5)
            irpd_df["dt"] = pd.to_datetime(irpd_df["date"])
            irpd_df = irpd_df.sort_values("dt")
            q1_irpd = irpd_df[irpd_df["dt"].dt.month == 1].copy()
            q1_irpd["year"] = q1_irpd["dt"].dt.year
            q1_irpd = q1_irpd.drop_duplicates(subset=["msa_clean", "year"], keep="last")
            for msa_code, grp in q1_irpd.groupby("msa_clean"):
                irpd_series_by_msa[str(msa_code)] = [
                    (int(yr), float(val)) for yr, val in zip(grp["year"], grp["value"])
                ]

        us_irpd_series: list[tuple[int, float]] = irpd_series_by_msa.get("00000", [])

        # BPS New Privately Owned Housing Units Authorized (Quarterly, linked via MSA_CODE = qcew_msa_code)
        bps_1_unit_series_by_msa: dict[str, list[tuple[str, float]]] = {}
        bps_5_units_series_by_msa: dict[str, list[tuple[str, float]]] = {}
        if not bps_df.empty:
            bps_df["msa_clean"] = bps_df["msa_code"].astype(str).str.strip().str.upper()
            bps_df["dt"] = pd.to_datetime(bps_df["date"], errors="coerce")
            bps_df = bps_df.dropna(subset=["dt"]).sort_values("dt")
            bps_df["quarter"] = bps_df["dt"].apply(lambda ts: f"{ts.year} Q{ts.quarter}")
            bps_df = bps_df.drop_duplicates(subset=["msa_clean", "quarter"], keep="last")

            for msa_code, grp in bps_df.groupby("msa_clean"):
                msa_key = str(msa_code)
                u1_valid = grp.dropna(subset=["UNITS_1_UNIT"])
                if not u1_valid.empty:
                    bps_1_unit_series_by_msa[msa_key] = [
                        (str(q), float(val))
                        for q, val in zip(u1_valid["quarter"], u1_valid["UNITS_1_UNIT"])
                    ]
                u5_valid = grp.dropna(subset=["UNITS_5_UNITS"])
                if not u5_valid.empty:
                    bps_5_units_series_by_msa[msa_key] = [
                        (str(q), float(val))
                        for q, val in zip(u5_valid["quarter"], u5_valid["UNITS_5_UNITS"])
                    ]

        crime_annual_by_city: dict[tuple[str, str], list[tuple[int, float]]] = {}
        if not ko_df.empty:
            ko_df["dt"] = pd.to_datetime(ko_df["date"])
            ko_df["year"] = ko_df["dt"].dt.year
            ko_df["q_num"] = ko_df["dt"].dt.quarter
            grouped_crime = (
                ko_df.groupby(["city_l", "state_l", "year"], as_index=False)
                .agg(
                    quarter_count=("q_num", "nunique"),
                    annual_total_crime=("total_crime", "sum"),
                )
            )
            complete_crime = grouped_crime[grouped_crime["quarter_count"] == 4].sort_values("year")
            for _, row in complete_crime.iterrows():
                key = (str(row["city_l"]), str(row["state_l"]))
                crime_annual_by_city.setdefault(key, []).append(
                    (int(row["year"]), float(row["annual_total_crime"]))
                )

        # 4. Per-metro metrics from city_data.db + global all-metro min/max & rank/percentile tracking
        metro_metrics: dict[int, dict] = {}
        crime_latest_entries: list[tuple[int, float]] = []
        rpp_latest_entries: list[tuple[int, float]] = []
        delay_latest_entries: list[tuple[int, float]] = []
        unemp_latest_entries: list[tuple[int, float]] = []

        with sqlite3.connect(self.city_db) as city_conn:
            for _, m_row in metros_df.iterrows():
                rid = int(m_row["region_id"])
                city_l = str(m_row["city_l"])
                state_l = str(m_row["state_l"])
                pop_code = (
                    str(m_row["population_fred"]).strip()
                    if pd.notna(m_row["population_fred"])
                    else ""
                )
                area_fips = (
                    str(m_row["area_fips_code"]).strip().zfill(5)
                    if pd.notna(m_row["area_fips_code"]) and str(m_row["area_fips_code"]).strip()
                    else ""
                )
                qcew_msa = (
                    str(m_row["qcew_msa_code"]).strip().upper()
                    if pd.notna(m_row["qcew_msa_code"]) and str(m_row["qcew_msa_code"]).strip()
                    else ""
                )

                population_series = list(pop_series_by_code.get(pop_code, []))
                earliest_pop_year = population_series[0][0] if population_series else None
                earliest_true_pop = population_series[0][1] if population_series else None
                latest_pop_year = population_series[-1][0] if population_series else None
                latest_true_pop = population_series[-1][1] if population_series else None
                irpd_series = list(irpd_series_by_msa.get(area_fips, []))

                crime_rate_series: list[tuple[int, float]] = []
                crime_fallback_years: list[int] = []
                crime_earliest_fallback_years: list[int] = []
                crime_latest_fallback_years: list[int] = []

                for yr, total_crimes in crime_annual_by_city.get((city_l, state_l), []):
                    exact_pop_thousands = pop_by_series_year.get((pop_code, yr))
                    has_exact_pop = exact_pop_thousands is not None and exact_pop_thousands > 0

                    if has_exact_pop:
                        true_population = exact_pop_thousands * 1000.0
                    elif population_series:
                        crime_fallback_years.append(yr)
                        if latest_pop_year is not None and yr > latest_pop_year:
                            true_population = latest_true_pop
                            crime_latest_fallback_years.append(yr)
                        else:
                            true_population = earliest_true_pop
                            crime_earliest_fallback_years.append(yr)
                    else:
                        true_population = None

                    if true_population is not None and true_population > 0:
                        rate_per_100k = (total_crimes / true_population) * 100_000.0
                        crime_rate_series.append((yr, rate_per_100k))

                latest_crime = crime_rate_series[-1] if crime_rate_series else None
                if latest_crime is not None:
                    crime_latest_entries.append((rid, latest_crime[1]))

                table_name = self.resolve_city_table_name(rid) or self.build_city_table_name(
                    str(m_row["city"]), str(m_row["state"]), rid
                )
                rpp_series: list[tuple[int, float]] = []
                delay_series: list[tuple[int, float]] = []
                unemp_series: list[tuple[str, float]] = []

                try:
                    city_df = pd.read_sql_query(
                        f"""
                        SELECT date,
                               rpp_all_items_value,
                               annual_hours_of_delay_per_auto_commuter,
                               unemployment_rate_avg
                        FROM "{table_name}"
                        ORDER BY date ASC
                        """,
                        city_conn,
                    )
                except Exception:
                    city_df = pd.DataFrame()

                if not city_df.empty:
                    city_df["dt"] = pd.to_datetime(city_df["date"])
                    city_df = city_df.sort_values("dt")
                    q1_df = city_df[city_df["dt"].dt.month == 1]

                    rpp_valid = q1_df.dropna(subset=["rpp_all_items_value"])
                    rpp_series = [
                        (int(ts.year), float(val))
                        for ts, val in zip(rpp_valid["dt"], rpp_valid["rpp_all_items_value"])
                    ]

                    delay_valid = q1_df.dropna(subset=["annual_hours_of_delay_per_auto_commuter"])
                    delay_series = [
                        (int(ts.year), float(val))
                        for ts, val in zip(
                            delay_valid["dt"],
                            delay_valid["annual_hours_of_delay_per_auto_commuter"],
                        )
                    ]

                    unemp_valid = city_df.dropna(subset=["unemployment_rate_avg"])
                    for ts, raw_val in zip(
                        unemp_valid["dt"], unemp_valid["unemployment_rate_avg"]
                    ):
                        val_float = float(raw_val)
                        pct_val = val_float * 100.0 if val_float <= 1.0 else val_float
                        q_label = f"{ts.year} Q{ts.quarter}"
                        unemp_series.append((q_label, pct_val))

                latest_rpp = rpp_series[-1] if rpp_series else None
                latest_delay = delay_series[-1] if delay_series else None
                latest_unemp = unemp_series[-1] if unemp_series else None

                if latest_rpp is not None:
                    rpp_latest_entries.append((rid, latest_rpp[1]))
                if latest_delay is not None:
                    delay_latest_entries.append((rid, latest_delay[1]))
                if latest_unemp is not None:
                    unemp_latest_entries.append((rid, latest_unemp[1]))

                metro_metrics[rid] = {
                    "population_series": population_series,
                    "earliest_pop_year": earliest_pop_year,
                    "latest_pop_year": latest_pop_year,
                    "irpd_series": irpd_series,
                    "bps_1_unit_series": list(bps_1_unit_series_by_msa.get(qcew_msa, [])),
                    "bps_5_units_series": list(bps_5_units_series_by_msa.get(qcew_msa, [])),
                    "crime_latest": latest_crime,
                    "crime_series": crime_rate_series,
                    "crime_fallback_years": crime_fallback_years,
                    "crime_earliest_fallback_years": crime_earliest_fallback_years,
                    "crime_latest_fallback_years": crime_latest_fallback_years,
                    "rpp_latest": latest_rpp,
                    "rpp_series": rpp_series,
                    "delay_latest": latest_delay,
                    "delay_series": delay_series,
                    "unemp_latest": latest_unemp,
                    "unemp_series": unemp_series,
                }

        def _min_max(entries: list[tuple[int, float]]) -> tuple[float | None, float | None]:
            if not entries:
                return (None, None)
            vals = [v for _, v in entries]
            return (min(vals), max(vals))

        def _compute_ranks_and_percentiles(
            entries: list[tuple[int, float]],
        ) -> dict[int, dict[str, float | int]]:
            if not entries:
                return {}
            s = pd.Series(
                [val for _, val in entries],
                index=[rid for rid, _ in entries],
                dtype=float,
            )
            total_n = len(s)
            ranks_min = s.rank(ascending=True, method="min").astype(int)
            ranks_avg = s.rank(ascending=True, method="average")
            if total_n > 1:
                pcts = ((ranks_avg - 1.0) / (total_n - 1.0)) * 100.0
            else:
                pcts = pd.Series(50.0, index=s.index)

            return {
                int(rid): {
                    "rank": int(ranks_min.loc[rid]),
                    "total": int(total_n),
                    "percentile": float(max(0.0, min(100.0, pcts.loc[rid]))),
                }
                for rid in s.index
            }

        crime_stats = _compute_ranks_and_percentiles(crime_latest_entries)
        rpp_stats = _compute_ranks_and_percentiles(rpp_latest_entries)
        delay_stats = _compute_ranks_and_percentiles(delay_latest_entries)
        unemp_stats = _compute_ranks_and_percentiles(unemp_latest_entries)

        for rid, m_data in metro_metrics.items():
            m_data["crime_stats"] = crime_stats.get(rid)
            m_data["rpp_stats"] = rpp_stats.get(rid)
            m_data["delay_stats"] = delay_stats.get(rid)
            m_data["unemp_stats"] = unemp_stats.get(rid)

        return {
            "forecasts": forecast_lookup,
            "forecast_ranges": {
                key: _min_max(entries) for key, entries in forecast_all_entries.items()
            },
            "forecast_stats": {
                key: _compute_ranks_and_percentiles(entries)
                for key, entries in forecast_all_entries.items()
            },
            "static_ranges": {
                "crime_per_100k": _min_max(crime_latest_entries),
                "rpp_all_items": _min_max(rpp_latest_entries),
                "delay_hours": _min_max(delay_latest_entries),
                "unemployment_pct": _min_max(unemp_latest_entries),
            },
            "static_stats": {
                "crime_per_100k": crime_stats,
                "rpp_all_items": rpp_stats,
                "delay_hours": delay_stats,
                "unemployment_pct": unemp_stats,
            },
            "us_irpd_series": us_irpd_series,
            "metros": metro_metrics,
        }