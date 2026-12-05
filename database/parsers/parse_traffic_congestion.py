"""This script was generated using Gemini Hydrogen 4.0 to parse the traffic congestion file."""

import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly

def parse_traffic_congestion(
    traffic_congestion_path: Path | str, sheet_name: str = "urban areas"
) -> pd.DataFrame:
    """
    Parses the traffic congestion workbook, flattens its multi-row headers,
    removes empty spacer rows, and adds a datetime 'Date' column from 'Year'.
    """
    # Read without headers to handle the 4-row multi-tier header structure
    raw_df = pd.read_excel(traffic_congestion_path, sheet_name=sheet_name, header=None)

    # Combine non-null strings across rows 0..3 into unique column names
    headers = []
    seen = {}
    for col_idx in range(raw_df.shape[1]):
        parts = [
            str(raw_df.iloc[r, col_idx]).strip()
            for r in range(4)
            if pd.notna(raw_df.iloc[r, col_idx])
        ]
        name = " ".join(parts) if parts else f"Column_{col_idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        headers.append(name)

    # Slice data rows starting after the blank spacer row (index 4)
    df = raw_df.iloc[5:].copy()
    df.columns = headers

    # Drop blank separator rows (present in 'summaries') and coerce Year to int
    df = df.dropna(how="all")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df.dropna(subset=["Year"]).copy()
    df["Year"] = df["Year"].astype(int)

    # Convert Year to datetime64[ns] using explicit '%Y' format
    df["Date"] = pd.to_datetime(df["Year"].astype(str), format="%Y")

    # Place 'Date' immediately after 'Year'
    cols = list(df.columns)
    cols.remove("Date")
    cols.insert(cols.index("Year") + 1, "Date")

    df_long = df[cols].reset_index(drop=True)

    # [EVAN] Gemini Hydrogen 4.0 has succeeded in parsing the file into a long format dataframe
    # However, additional processing is still required. The first step is to drop all unnecessary columns.

    COLUMNS_TO_DROP = [
        "Population Group",
        "Year",
        "Population (000)",
        "Rank",
        "Average State Gasoline Cost ($/gallon)",
        "Average State Diesel Cost ($/gallon)",
        "Rank_2",
        "Rank_3",
        "Rank_4",
        "Rank_5",
        "Rank_6",
        "Rank_7",
        "Freeway Planning Time Index 95th Percentile Value",
        "Rank_8",
        "Rank_9",
        "Rank_10"
    ]

    # This column and all columns to the right of it should be dropped from the dataset.
    COLUMN_TO_DROP_ALL_FROM_RIGHT = "Truck-based Statistics Total Delay (Person-Hours) (000)"

    COLUMN_RENAME_DICT = {
        "Date": "date",
        "Area Group": "area_group",
        "Urban Area": "urban_area",
        "Primary State Code": "state",
        "Auto Commuters (000)": "auto_commuters",
        "Freeway Daily Vehicle- Miles of Travel (000)": "freeway_daily_vehicle_miles_of_travel",
        "Arterial Street Daily Vehicle- Miles of Travel (000)": "arterial_street_daily_vehicle_miles_of_travel",
        "Cost Components Value of Time ($/hour)": "individual_value_of_time_dollar_per_hour",
        "Commercial Value of Time ($/hour)": "commercial_value_of_time_dollar_per_hour",
        r"Congested Travel (% of peak VMT)": "congested_travel_pct_of_peak_vmt",
        r"Congested System (% of lane-miles)": "congested_system_pct_of_lane_miles",
        "Number of Rush Hours (time when system may be congested)": "number_of_rush_hours",
        "Annual Excess Fuel Consumed Total Gallons (000)": "annual_excess_fuel_consumed_total_gallons",
        "Gallons per Auto Commuter": "annual_excess_fuel_consumed_gallons_per_auto_commuter",
        "Annual Hours of Delay Total Delay (Person-Hours) (000)": "annual_hours_of_delay_total_person_hours",
        "per Auto Commuter": "annual_hours_of_delay_per_auto_commuter",
        "Travel Time Index Value": "travel_time_index",
        "Commuter Stress Index Value": "commuter_stress_index",
        "Annual Congestion Cost (2024 $) Total Dollars (million)": "annual_congestion_cost_total_in_millions_of_2024_dollars",
        "per Auto Commuter ($)": "annual_congestion_cost_per_auto_commuter_in_2024_dollars"
    }

    COLUMNS_TO_GROUP_BY = [
        "area_group",
        "urban_area",
        "state"
    ]

    df_long.drop(columns=COLUMNS_TO_DROP, inplace = True)
    df_long = df_long.iloc[:, :df_long.columns.get_loc(COLUMN_TO_DROP_ALL_FROM_RIGHT)] # Used Gemini Hydrogen 4.0 for drop logic
    df_long.rename(columns=COLUMN_RENAME_DICT, inplace = True)

    """
        #   Column                                                    Non-Null Count  Dtype
    ---  ------                                                    --------------  -----
    0   area_group                                                4343 non-null   object
    1   urban_area                                                4343 non-null   object
    2   state                                                     4343 non-null   object
    3   date                                                      4343 non-null   datetime64[ns]
    4   auto_commuters                                            4343 non-null   object
    5   freeway_daily_vehicle_miles_of_travel                     4343 non-null   object
    6   arterial_street_daily_vehicle_miles_of_travel             4343 non-null   object
    7   individual_value_of_time_dollar_per_hour                  4343 non-null   object
    8   commercial_value_of_time_dollar_per_hour                  4343 non-null   object
    9   congested_travel_pct_of_peak_vmt                          806 non-null    object
    10  congested_system_pct_of_lane_miles                        806 non-null    object
    11  number_of_rush_hours                                      807 non-null    object
    12  annual_excess_fuel_consumed_total_gallons                 4343 non-null   object
    13  annual_excess_fuel_consumed_gallons_per_auto_commuter     4343 non-null   object
    14  annual_hours_of_delay_total_person_hours                  4343 non-null   object
    15  annual_hours_of_delay_per_auto_commuter                   4343 non-null   object
    16  travel_time_index                                         4343 non-null   object
    17  commuter_stress_index                                     808 non-null    object
    18  annual_congestion_cost_total_in_millions_of_2024_dollars  4343 non-null   object
    19  annual_congestion_cost_per_auto_commuter_in_2024_dollars  4343 non-null   object
    """
    # As seen above, it is necessary to convert numeric columns to numeric.

    NUMERIC_COLUMNS = [
        "auto_commuters",
        "freeway_daily_vehicle_miles_of_travel",
        "arterial_street_daily_vehicle_miles_of_travel",
        "individual_value_of_time_dollar_per_hour",
        "commercial_value_of_time_dollar_per_hour",
        "congested_travel_pct_of_peak_vmt",
        "congested_system_pct_of_lane_miles",
        "number_of_rush_hours",
        "annual_excess_fuel_consumed_total_gallons",
        "annual_excess_fuel_consumed_gallons_per_auto_commuter",
        "annual_hours_of_delay_total_person_hours",
        "annual_hours_of_delay_per_auto_commuter",
        "travel_time_index",
        "commuter_stress_index",
        "annual_congestion_cost_total_in_millions_of_2024_dollars",
        "annual_congestion_cost_per_auto_commuter_in_2024_dollars"
    ]

    # Used Gemini Hydrogen 4.0 to convert these columns to numeric
    df_long[NUMERIC_COLUMNS] = df_long[NUMERIC_COLUMNS].astype(float)
    
    # Only rows where area_group is "101" have a fully populated time series, which means
    # that these values should be converted to quarterly
    df_long101 = df_long[df_long["area_group"] == "101"]
    quarterly_traffic_congestion101 = convert_annual_to_quarterly(
        df = df_long101,
        method = "interpolate",
        date_col = "date",
        group_cols = COLUMNS_TO_GROUP_BY
    )

    # The remaining rows do not need frequency conversion since only the most recent row of values will be
    # used for cost-benefit analysis. None of these rows will be used for prediction.
    df_long393 = df_long[df_long["area_group"] != "101"]

    final_df = pd.concat([quarterly_traffic_congestion101, df_long393], ignore_index = True)
    return final_df