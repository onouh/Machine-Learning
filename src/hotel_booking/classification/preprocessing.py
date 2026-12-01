from pathlib import Path

import pandas as pd


# ==================== PATHS ====================

ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = ROOT / "data/processed/H2_cleaned.csv"

OUTPUT_PATH = ROOT / "data/processed/H2_classification.csv"


# ==================== LEAKAGE ====================

LEAKAGE_COLUMNS = [
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "TotalOfSpecialRequests",
    "RequiredCarParkingSpaces",
    "ADR",
    "DepositType",
]


# ==================== PREPROCESSING ====================

def MakeClassificationCSV():

    # 1. Load shared cleaned dataset
    df = pd.read_csv(INPUT_PATH)

    df.columns = df.columns.str.strip()

    print("Initial shape:", df.shape)

    # 2. Remove leakage-risk columns
    df = df.drop(columns=LEAKAGE_COLUMNS)

    # 3. Handle missing values
    df["Children"] = df["Children"].fillna(0)

    df["Country"] = df["Country"].fillna("Unknown")

    df["Agent"] = df["Agent"].fillna(0)

    # 4. Feature engineering
    df["has_agent"] = (df["Agent"] != 0).astype(int)

    df["total_guests"] = (
        df["Adults"] + df["Children"] + df["Babies"]
    )

    df["total_nights"] = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    df["has_children"] = (
        (df["Children"] + df["Babies"]) > 0
    ).astype(int)

    df["is_prev_canceller"] = (
        df["PreviousCancellations"] > 0
    ).astype(int)

    # 5. Convert arrival date to numerical feature
    df["date"] = pd.to_datetime(df["date"])

    df["arrival_days"] = (
        df["date"] - pd.Timestamp("2015-01-01")
    ).dt.days

    df = df.drop(columns=["date"])

    # 6. Save classification dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    # 7. Display information
    print("\nFinal shape:", df.shape)

    print("\nRemaining missing values:")
    print(df.isnull().sum().sum())

    print("\nFinal columns:")
    print(df.columns.tolist())

    print("\nTarget distribution:")
    print(df["IsCanceled"].value_counts())

    print("\nDataset saved to:", OUTPUT_PATH)

    return df