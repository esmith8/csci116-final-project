"""Importing utility in populate_database didn't work, so the very simple parsing for the enrollment csv is contained here."""

import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly

def parse_enrollment(enrollment_path: Path | str) -> pd.DataFrame:
    enrollment_df = pd.read_csv(enrollment_path,
                                thousands=",", # Suggested by Gemini Hydrogen 4.0 
                                dtype = {"enrollment": int})
    enrollment_df["date"] = pd.to_datetime(enrollment_df["year"], format = "%Y")
    enrollment_df.drop(columns=["year"], inplace = True)
    enrollment_df = convert_annual_to_quarterly(
        df = enrollment_df,
        method = "interpolate",
        group_cols = [
            "institution",
            "city",
            "state"
        ]
    )
    return enrollment_df