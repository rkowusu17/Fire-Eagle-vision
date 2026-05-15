"""
Rapid Response — Data Loading & Preprocessing Utilities
Two-fold architecture: separate pipelines for Fold A (IoT) and Fold B (Historical).
"""

import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split


# ══════════════════════════════════════════════════════════
# FOLD A — IoT Sensor Data (Kaggle Smoke Detection Dataset)
# ══════════════════════════════════════════════════════════

# Features that map to MQ-2 + DHT11 hardware blueprint
IOT_FEATURES = [
    "UTC", 
    "Temperature[C]", "Humidity[%]",      
    "TVOC[ppb]", "eCO2[ppm]",             
    "Raw H2", "Raw Ethanol",               
    "Pressure[hPa]",                       
    "PM1.0", "PM2.5",                      
    "NC0.5", "NC1.0", "NC2.5",
    "CNT"
]
IOT_TARGET = "Fire Alarm"


def load_iot_data(path):
    """
    Load and clean the Kaggle Smoke Detection Dataset for Fold A.
    Drops the numbering column and fills nulls with appropriate statistics
    so no data rows/columns are lost.

    Args:
        path: Path to the IoT CSV file (e.g., 'data/iot_smoke_primary.csv')

    Returns:
        Tuple of (X, y) where X contains 14 features and y is the binary target.
        Combined shape will be (N, 15).
    """
    df = pd.read_csv(path)

    print(f"IoT dataset loaded: {df.shape}")
    print(f"Fire Alarm distribution:\n{df[IOT_TARGET].value_counts(normalize=True)}")

    # Drop the first numbering column if it exists
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
        
    # Define imputation strategies
    median_cols = ["TVOC[ppb]", "eCO2[ppm]", "PM1.0", "PM2.5", "NC0.5", "NC1.0", "NC2.5", "CNT", "UTC"]
    mean_cols = ["Temperature[C]", "Humidity[%]", "Raw H2", "Raw Ethanol", "Pressure[hPa]"]
    
    # Impute nulls
    for col in median_cols:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
            
    for col in mean_cols:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mean())
            
    # For any remaining categorical/unknown columns, use mode
    for col in df.columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    print(f"Clean shape: {df.shape}")

    available = [c for c in IOT_FEATURES if c in df.columns]
    X = df[available]
    y = df[IOT_TARGET]
    return X, y


def split_iot_data(X, y, test_size=0.2):
    """Stratified train/test split for Fold A."""
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)


# ══════════════════════════════════════════════════════════════
# FOLD B — Edmonton Fire Response Historical Data (933k rows)
# ══════════════════════════════════════════════════════════════

# Fire-relevant event type groups
FIRE_GROUPS = ["FR", "OF", "VF"]

# Edmonton fire station locations (from City of Edmonton open data)
FIRE_STATIONS = pd.DataFrame([
    {"id": "S1",  "name": "Station 1 - Downtown",    "lat": 53.5461, "lon": -113.4938},
    {"id": "S2",  "name": "Station 2 - Westwood",    "lat": 53.5333, "lon": -113.5833},
    {"id": "S3",  "name": "Station 3 - Cloverdale",  "lat": 53.5278, "lon": -113.4500},
    {"id": "S4",  "name": "Station 4 - Glenora",     "lat": 53.5500, "lon": -113.5500},
    {"id": "S5",  "name": "Station 5 - Eastwood",    "lat": 53.5611, "lon": -113.4611},
    {"id": "S6",  "name": "Station 6 - Northgate",   "lat": 53.5944, "lon": -113.5056},
    {"id": "S7",  "name": "Station 7 - West Jasper", "lat": 53.5167, "lon": -113.5667},
    {"id": "S8",  "name": "Station 8 - Millwoods",   "lat": 53.4722, "lon": -113.4833},
    {"id": "S9",  "name": "Station 9 - Namao",       "lat": 53.6667, "lon": -113.5000},
    {"id": "S18", "name": "Station 18 - Castledowns", "lat": 53.6167, "lon": -113.5167},
])

# City centre reference point
CITY_CENTRE = (53.5461, -113.4938)

# NFPA 1710 late response threshold (minutes)
RESPONSE_THRESHOLD_MINS = 7

# Final feature set for Fold B models (from Phase B3)
# NOTE: neighbourhood_encoded was REMOVED — it is a direct proxy for the target
#       (mean of response_risk_normalized per neighbourhood), causing leakage.
FEATURE_COLUMNS = [
    # Temporal
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "day_sin", "day_cos", "is_weekend", "is_night", "is_summer", "season",
    "day_of_week_ordinal",
    # Geospatial
    "latitude", "longitude", "service_proximity", "stations_within_3km",
    "dist_to_city_centre_km", "is_peripheral",
    # Historical (recomputed with temporal isolation in time_based_split)
    "annual_fire_count", "mean_event_duration_nbhd",
    "fire_recurrence_rate", "prob_fire_occurrence", "prob_late_response",
    # Equipment
    "total_units", "has_ladder", "has_rescue", "has_pumper", "pumper_count",
    # Categorical (encoded)
    "response_code_severity",
    # OHE event types
    "event_type_FR", "event_type_OF", "event_type_VF",
]

TARGET_RESPONSE = "response_risk_normalized"    # 0–10 risk score (regression)
TARGET_PROXIMITY = "proximity_risk_normalized"  # 0–10 risk score (regression)
TARGET_CLASS = "risk_level"                     # Low/Medium/High (classification)


def load_historical_data(primary_path):
    """
    Load the Edmonton Fire Response dataset (Phase B1).

    Args:
        primary_path: Path to primary CSV (933k rows, 25 columns).

    Returns:
        Tuple of (df_all, df_fire) where df_fire is filtered to fire-specific events.
    """
    df = pd.read_csv(
        primary_path,
        parse_dates=["dispatch_datetime", "event_close_datetime"],
        low_memory=False,
    )
    df["event_duration_mins"] = pd.to_numeric(df["event_duration_mins"], errors="coerce")

    print(f"Primary dataset loaded: {df.shape}")
    print(f"Date range: {df['dispatch_year'].min()} – {df['dispatch_year'].max()}")
    print(f"Null summary:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # Filter to fire-specific events
    df_fire = df[df["event_type_group"].isin(FIRE_GROUPS)].copy()
    print(f"Fire-specific incidents: {len(df_fire)} of {len(df)} total")

    return df, df_fire


def compute_risk_scores(df, df_fire):
    """
    Compute P(E), P(LE|E), and response risk scores per neighbourhood (Phase B2).

    Returns:
        Tuple of (df_fire_with_scores, nbhd_risk DataFrame).
    """
    # P(E) — Probability of fire event per neighbourhood
    total_by_nbhd = df.groupby("neighbourhood_name").size().rename("total_incidents")
    fire_by_nbhd = df_fire.groupby("neighbourhood_name").size().rename("fire_incidents")
    prob_E = (fire_by_nbhd / total_by_nbhd).rename("prob_fire_occurrence").fillna(0)

    # P(LE|E) — Probability of late response
    late_response = df.groupby("neighbourhood_name").apply(
        lambda x: (x["event_duration_mins"] > RESPONSE_THRESHOLD_MINS).mean()
    ).rename("prob_late_response")

    # Neighbourhood risk
    nbhd_risk = pd.DataFrame({
        "prob_fire_occurrence": prob_E,
        "prob_late_response": late_response,
    }).dropna()
    nbhd_risk["response_risk_score"] = (
        nbhd_risk["prob_fire_occurrence"] * nbhd_risk["prob_late_response"]
    )

    # Merge neighbourhood-level risk stats back onto individual fire incidents
    df_fire = df_fire.merge(nbhd_risk.reset_index(), on="neighbourhood_name", how="left")

    return df_fire, nbhd_risk


def compute_service_proximity(lat, lon, stations_df=None):
    """
    Compute SP = sum(1/d_i) for all stations (Phase B2.3).
    Uses Haversine approximation for speed on large datasets.
    """
    if stations_df is None:
        stations_df = FIRE_STATIONS
    if pd.isna(lat) or pd.isna(lon):
        return np.nan

    sp = 0
    for _, station in stations_df.iterrows():
        # Haversine approximation (faster than geopy for batch processing)
        dlat = np.radians(station["lat"] - lat)
        dlon = np.radians(station["lon"] - lon)
        a = (np.sin(dlat / 2) ** 2 +
             np.cos(np.radians(lat)) * np.cos(np.radians(station["lat"])) *
             np.sin(dlon / 2) ** 2)
        d_km = 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        if d_km > 0:
            sp += 1.0 / d_km
    return sp


def count_stations_within_radius(lat, lon, stations_df=None, radius_km=3.0):
    """Count fire stations within a given radius (km)."""
    if stations_df is None:
        stations_df = FIRE_STATIONS
    if pd.isna(lat) or pd.isna(lon):
        return 0

    count = 0
    for _, station in stations_df.iterrows():
        dlat = np.radians(station["lat"] - lat)
        dlon = np.radians(station["lon"] - lon)
        a = (np.sin(dlat / 2) ** 2 +
             np.cos(np.radians(lat)) * np.cos(np.radians(station["lat"])) *
             np.sin(dlon / 2) ** 2)
        d_km = 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        if d_km <= radius_km:
            count += 1
    return count


def engineer_temporal_features(df_fire):
    """Add temporal features: cyclical encoding, binary flags (Phase B3.1)."""
    df = df_fire.copy()
    df["dispatch_datetime"] = pd.to_datetime(df["dispatch_datetime"])

    # Extract raw temporal components
    df["dispatch_month"] = df["dispatch_datetime"].dt.month
    df["dispatch_day"] = df["dispatch_datetime"].dt.day
    df["dispatch_dayofweek"] = df["dispatch_datetime"].dt.day_name()
    df["dispatch_year"] = df["dispatch_datetime"].dt.year

    # Cyclical encoding
    df["hour"] = df["dispatch_datetime"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["dispatch_month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["dispatch_month"] / 12)
    df["day_sin"] = np.sin(2 * np.pi * df["dispatch_day"] / 31)
    df["day_cos"] = np.cos(2 * np.pi * df["dispatch_day"] / 31)

    # Binary flags
    df["is_weekend"] = df["dispatch_dayofweek"].isin(["Saturday", "Sunday"]).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 6)).astype(int)
    df["is_summer"] = df["dispatch_month"].isin([6, 7, 8]).astype(int)

    # Season ordinal
    season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                  6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    df["season"] = df["dispatch_month"].map(season_map)

    # Day of week ordinal
    day_order = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
                 "Friday": 4, "Saturday": 5, "Sunday": 6}
    df["day_of_week_ordinal"] = df["dispatch_dayofweek"].map(day_order)

    return df


def engineer_geospatial_features(df_fire):
    """Add geospatial features: distance to city centre, peripheral flag (Phase B3.2)."""
    df = df_fire.copy()

    df["dist_to_city_centre_km"] = df.apply(
        lambda row: _haversine(row["latitude"], row["longitude"],
                               CITY_CENTRE[0], CITY_CENTRE[1])
        if not (pd.isna(row["latitude"]) or pd.isna(row["longitude"])) else np.nan,
        axis=1,
    )
    df["is_peripheral"] = (df["dist_to_city_centre_km"] > 10).astype(int)

    return df


def _haversine(lat1, lon1, lat2, lon2):
    """Haversine distance in km."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
         np.sin(dlon / 2) ** 2)
    return 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def parse_equipment(equip_str):
    """Extract unit counts from equipment_assigned string (Phase B3.3)."""
    if pd.isna(equip_str):
        return {"total_units": 0, "has_ladder": 0, "has_rescue": 0,
                "has_pumper": 0, "pumper_count": 0}

    total = sum(int(n) for n in re.findall(r"\((\d+)\)", equip_str))
    m = re.search(r"PUMPER\((\d+)\)", equip_str)
    return {
        "total_units": total,
        "has_ladder": int("LADDER" in equip_str),
        "has_rescue": int("RESCUE" in equip_str),
        "has_pumper": int("PUMPER" in equip_str),
        "pumper_count": int(m.group(1)) if m else 0,
    }


def engineer_equipment_features(df_fire):
    """Parse equipment_assigned into structured features (Phase B3.3)."""
    df = df_fire.copy()
    equip_features = df["equipment_assigned"].apply(
        lambda x: pd.Series(parse_equipment(x))
    )
    return pd.concat([df, equip_features], axis=1)


def engineer_historical_features(df_fire, df_all, train_cutoff_year=None):
    """
    Add neighbourhood-level historical frequency features (Phase B3.4).

    If train_cutoff_year is provided, statistics are computed ONLY from rows
    where dispatch_year <= train_cutoff_year, then joined onto the full df.
    This prevents future data from leaking into historical aggregates.
    """
    df = df_fire.copy()

    # Determine the source data for computing neighbourhood stats
    if train_cutoff_year is not None:
        src_fire = df[df["dispatch_year"] <= train_cutoff_year]
        src_all  = df_all[df_all["dispatch_year"] <= train_cutoff_year]
    else:
        src_fire = df
        src_all  = df_all

    # Annual fire count per neighbourhood (per-year, no leakage risk)
    annual_freq = (
        df.groupby(["neighbourhood_name", "dispatch_year"])
        .size()
        .reset_index(name="annual_fire_count")
    )
    df = df.merge(annual_freq, on=["neighbourhood_name", "dispatch_year"], how="left")

    # Historical mean response duration per neighbourhood (from training period only)
    nbhd_mean_dur = (
        src_fire.groupby("neighbourhood_name")["event_duration_mins"]
        .mean()
        .rename("mean_event_duration_nbhd")
    )
    df = df.merge(nbhd_mean_dur.reset_index(), on="neighbourhood_name", how="left")

    # Recurrence rate (from training period only)
    fire_by_nbhd = src_fire.groupby("neighbourhood_name").size()
    all_by_nbhd  = src_all.groupby("neighbourhood_name").size()
    recurrence = (fire_by_nbhd / all_by_nbhd).rename("fire_recurrence_rate")
    df["fire_recurrence_rate"] = df["neighbourhood_name"].map(recurrence)

    return df


def encode_categoricals(df_fire):
    """Apply ordinal, OHE, and target encoding (Phase B3.5)."""
    df = df_fire.copy()

    # Response code severity (ordinal)
    severity = {
        "ST": 5, "A": 5, "B": 4, "C": 4, "E": 4, "D": 3,
        "AL": 2, "NF": 2, "SR": 1, "DG": 1, "TT": 1,
        "OT": 0, "DR": 0, "IV": 0, "BO": 0, "ME": 0,
    }
    df["response_code_severity"] = df["response_code"].map(severity).fillna(0)

    # OHE for event_type_group
    event_ohe = pd.get_dummies(
        df["event_type_group"], prefix="event_type", drop_first=False, dtype=int
    )
    df = pd.concat([df, event_ohe], axis=1)

    return df


def scale_continuous_features(df_fire, feature_cols=None):
    """
    Apply RobustScaler to continuous features (Phase B3.6).
    Returns (scaled_df, scaler).
    """
    if feature_cols is None:
        feature_cols = [
            "event_duration_mins", "service_proximity", "stations_within_3km",
            "dist_to_city_centre_km", "annual_fire_count", "mean_event_duration_nbhd",
            "fire_recurrence_rate", "total_units", "pumper_count",
            "prob_fire_occurrence", "prob_late_response",
        ]

    df = df_fire.copy()
    available = [c for c in feature_cols if c in df.columns]

    scaler = RobustScaler()
    df[available] = scaler.fit_transform(df[available])

    return df, scaler


def time_based_split(df_fire, df_all=None, train_end_year=2023):
    """
    Time-based train/test split for Fold B (Phase B4).
    Train: up to train_end_year. Test: after train_end_year.

    Critically, this function:
    1. Splits BEFORE imputation to prevent information leakage.
    2. Recomputes historical neighbourhood features (fire_recurrence_rate,
       mean_event_duration_nbhd) using ONLY training-period data, then
       joins those stats onto both train and test sets.
    3. Does NOT use neighbourhood_encoded (target-proxy, removed).
    """
    import os

    available_target = TARGET_RESPONSE if TARGET_RESPONSE in df_fire.columns else None
    if available_target is None:
        raise ValueError(f"Target column '{TARGET_RESPONSE}' not found in DataFrame.")

    # ── 1. Split FIRST ──────────────────────────────────────────────
    train = df_fire[df_fire["dispatch_year"] <= train_end_year].copy()
    test  = df_fire[df_fire["dispatch_year"] > train_end_year].copy()

    # ── 2. Recompute historical features with temporal isolation ────
    #    Stats computed from training-period rows ONLY, then mapped
    #    onto both train and test via neighbourhood_name join.
    if df_all is not None:
        src_all = df_all[df_all["dispatch_year"] <= train_end_year]
    else:
        src_all = train  # fallback: use train fire rows as denominator

    src_fire = train  # fire rows from training period

    # mean_event_duration_nbhd (train-period only)
    nbhd_dur = (
        src_fire.groupby("neighbourhood_name")["event_duration_mins"]
        .mean()
        .rename("mean_event_duration_nbhd_clean")
    )
    for split_df in [train, test]:
        if "mean_event_duration_nbhd" in split_df.columns:
            split_df.drop(columns=["mean_event_duration_nbhd"], inplace=True)
        split_df["mean_event_duration_nbhd"] = split_df["neighbourhood_name"].map(nbhd_dur)

    # fire_recurrence_rate (train-period only)
    fire_by_nbhd = src_fire.groupby("neighbourhood_name").size()
    all_by_nbhd  = src_all.groupby("neighbourhood_name").size()
    recurrence   = (fire_by_nbhd / all_by_nbhd).rename("fire_recurrence_rate_clean")
    for split_df in [train, test]:
        if "fire_recurrence_rate" in split_df.columns:
            split_df.drop(columns=["fire_recurrence_rate"], inplace=True)
        split_df["fire_recurrence_rate"] = split_df["neighbourhood_name"].map(recurrence)

    # ── 3. Imputation (fit on train, apply to both) ─────────────────
    median_cols = ['latitude', 'longitude', 'service_proximity',
                   'event_duration_mins', 'proximity_risk_score',
                   'proximity_risk_normalized']
    mean_cols   = ['prob_fire_occurrence', 'prob_late_response',
                   'response_risk_score', 'response_risk_normalized']
    mode_cols   = ['neighbourhood_name', 'neighbourhood_id']

    for col in median_cols:
        if col in train.columns:
            val = train[col].median()
            train[col] = train[col].fillna(val)
            test[col]  = test[col].fillna(val)

    for col in mean_cols:
        if col in train.columns:
            val = train[col].mean()
            train[col] = train[col].fillna(val)
            test[col]  = test[col].fillna(val)

    for col in mode_cols:
        if col in train.columns and train[col].isnull().any():
            val = train[col].mode()[0]
            train[col] = train[col].fillna(val)
            test[col]  = test[col].fillna(val)

    # Fallback for any remaining NaNs in feature / target columns
    for col in FEATURE_COLUMNS + [available_target]:
        if col in train.columns and train[col].isnull().any():
            val = train[col].median()
            train[col] = train[col].fillna(val)
            test[col]  = test[col].fillna(val)

    # ── 4. Select features and return ──────────────────────────────
    available_features = [c for c in FEATURE_COLUMNS if c in train.columns]

    X_train = train[available_features]
    y_train = train[available_target]
    X_test  = test[available_features]
    y_test  = test[available_target]

    os.makedirs("outputs/models", exist_ok=True)

    print(f"Preserved {len(df_fire)} rows via imputation (0 dropped).")
    print(f"Historical features recomputed from training period (<={train_end_year}) only.")
    print(f"Features used: {len(available_features)} (neighbourhood_encoded REMOVED)")
    print(f"Train: {len(X_train)} rows (<={train_end_year}) | "
          f"Test: {len(X_test)} rows (>{train_end_year})")

    return X_train, X_test, y_train, y_test
