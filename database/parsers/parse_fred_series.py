"""The purpose of this file is to parse a list of FRED series into a single dataframe, ensuring that all data
is converted to a quarterly frequency."""

import time
import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly, convert_daily_monthly_to_quarterly, convert_semiannual_to_quarterly
from fredapi import Fred

def parse_fred_series(list_of_fred_series: list[str],
                      api_key: str,
                      x13_folder: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fred = Fred(api_key = api_key)
    list_of_fred_dataframes = []
    list_of_fred_info = []
    api_calls = 0 # Used Gemini Hydrogen 4.0 for api call sleep logic
    for series_code in list_of_fred_series:
        # My API key got blocked by FRED for trying to make more than 120 API requests per minute,
        # so this should fix the problem by only performing 110 and then waiting an additional full minute.
        if api_calls >= 110:
            print("Reached 110 FRED API calls. Waiting 60 seconds to refresh API limit")
            time.sleep(60)
            api_calls = 0
        print(f"Parsing FRED Series: {series_code}")
        fred_series = fred.get_series(series_code)
        api_calls += 1

        # Used Gemini Hydrogen 4.0 to convert the series to a dataframe
        fred_df = fred_series.rename_axis("date").reset_index(name="value")

        # Adding the series code as an additional column, so the source of this series
        # can be identified and matched to the relevant rows later (based on the series code)
        fred_df["series_code"] = series_code

        # Used Gemini Hydrogen 4.0 to get the information from FRED about the series frequency
        info = fred.get_series_info(series_code)
        api_calls += 1
        frequency = info["frequency"]

        if frequency in ["Daily",
                         "Weekly",
                         "Biweekly",
                         "Monthly"]:
            fred_df = convert_daily_monthly_to_quarterly(
                df = fred_df,
                aggregation_function = "mean",
                date_column_name = "date"
            )

        elif frequency == "Annual":
            fred_df = convert_annual_to_quarterly(
                df = fred_df,
                method = "interpolate",
                date_col = "date"
            )

        elif frequency == "Semiannual":
            fred_df = convert_semiannual_to_quarterly(
                df = fred_df,
                method = "interpolate",
                date_col = "date"
            )

        # Now that the frequency of the dataframe is quarterly, it can
        # be appended to the list of fred dataframes
        list_of_fred_dataframes.append(fred_df)

        # Additionally, the info of the series should be added to a
        # separate list so it can be referenced for future use.
        info_df = pd.DataFrame([info])
        info_df.rename(columns={"id":"fred_code"}, inplace = True)
        list_of_fred_info.append(info_df)
    
    fred_series_dataframe = pd.concat(list_of_fred_dataframes, ignore_index = True)
    fred_info_dataframe = pd.concat(list_of_fred_info, ignore_index = True)
    return fred_series_dataframe, fred_info_dataframe