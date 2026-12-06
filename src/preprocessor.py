"""
Stage 2 & 3: Data Preprocessing and Feature Extraction
Cleans raw CSV forensic logs (handles missing values, removes duplicates,
normalizes fields) and extracts numerical features suitable for Isolation Forest.
"""

from __future__ import annotations

import ipaddress
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["timestamp", "user", "event_type", "ip_address", "risk_level"]

RISK_LEVEL_MAP = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


def is_external_ip(ip_str: str) -> int:
    """Return 1 if the IP address is external/public or invalid, 0 if private/loopback."""
    if not isinstance(ip_str, str) or ip_str.strip() in ("", "Unknown"):
        return 1
    try:
        ip_obj = ipaddress.ip_address(ip_str.strip())
        if ip_obj.is_private or ip_obj.is_loopback:
            return 0
        return 1
    except ValueError:
        return 1


def load_and_preprocess_logs(
    source: Any,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Load forensic logs from a CSV path, file-like object, or DataFrame,
    then clean missing values, remove duplicates, and normalize text fields.

    Returns:
        cleaned_df: Cleaned DataFrame with parsed timestamps.
        stats: Dictionary summarizing preprocessing actions.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    # Normalize column names to lowercase snake_case
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
        )

    raw_rows = len(df)

    # 1. Remove duplicate records
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = raw_rows - len(df)

    # 2. Count and handle missing values
    missing_values_count = int(df[REQUIRED_COLUMNS].isna().sum().sum())

    df["user"] = df["user"].fillna("Unknown").astype(str).str.strip()
    df["event_type"] = df["event_type"].fillna("Unknown Event").astype(str).str.strip()
    df["ip_address"] = df["ip_address"].fillna("Unknown").astype(str).str.strip()
    df["risk_level"] = (
        df["risk_level"]
        .fillna("Low")
        .astype(str)
        .str.strip()
        .str.title()
    )

    # Normalize empty strings after stripping
    df.loc[df["user"] == "", "user"] = "Unknown"
    df.loc[df["event_type"] == "", "event_type"] = "Unknown Event"
    df.loc[df["ip_address"] == "", "ip_address"] = "Unknown"
    df.loc[~df["risk_level"].isin(["Low", "Medium", "High", "Critical"]), "risk_level"] = "Low"

    if "details" not in df.columns:
        df["details"] = "No additional log details provided"
    else:
        df["details"] = df["details"].fillna("No additional log details provided").astype(str).str.strip()

    if "event_id" not in df.columns:
        df["event_id"] = [f"EVT-{i + 1:04d}" for i in range(len(df))]

    # 3. Parse timestamps and drop rows with unparseable timestamps
    df["parsed_timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_timestamps = int(df["parsed_timestamp"].isna().sum())
    df = df.dropna(subset=["parsed_timestamp"]).reset_index(drop=True)
    df["timestamp"] = df["parsed_timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    stats = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": missing_values_count,
        "invalid_timestamps_dropped": invalid_timestamps,
    }
    return df, stats


def extract_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stage 3: Feature Extraction
    Converts forensic event fields (timestamp, user, event_type, ip_address, risk_level)
    into a clean numerical feature matrix for Isolation Forest.

    Returns:
        enriched_df: Copy of df with interpretable helper columns (hour, is_off_hours, is_external_ip).
        feature_matrix: Standardized numerical DataFrame ready for ML modeling.
    """
    enriched = df.copy()
    ts = pd.to_datetime(enriched["parsed_timestamp"])

    # Temporal behavioral features
    enriched["hour"] = ts.dt.hour
    enriched["day_of_week"] = ts.dt.dayofweek
    enriched["is_off_hours"] = ((enriched["hour"] < 7) | (enriched["hour"] > 19)).astype(int)
    enriched["is_weekend"] = (enriched["day_of_week"] >= 5).astype(int)

    # Network & Risk numerical features
    enriched["is_external_ip"] = enriched["ip_address"].apply(is_external_ip).astype(int)
    enriched["risk_score_num"] = (
        enriched["risk_level"].str.lower().map(RISK_LEVEL_MAP).fillna(1).astype(float)
    )

    # Frequency encoding (rare users, rare IPs, rare event types stand out as anomalies)
    total_rows = max(len(enriched), 1)
    user_freq = enriched["user"].map(enriched["user"].value_counts()) / total_rows
    event_freq = enriched["event_type"].map(enriched["event_type"].value_counts()) / total_rows
    ip_freq = enriched["ip_address"].map(enriched["ip_address"].value_counts()) / total_rows

    enriched["user_rarity"] = 1.0 - user_freq
    enriched["event_rarity"] = 1.0 - event_freq
    enriched["ip_rarity"] = 1.0 - ip_freq

    # Deterministic categorical integer encoding
    user_code = pd.Categorical(enriched["user"]).codes.astype(float)
    event_code = pd.Categorical(enriched["event_type"]).codes.astype(float)
    ip_code = pd.Categorical(enriched["ip_address"]).codes.astype(float)

    feature_df = pd.DataFrame(
        {
            "hour": enriched["hour"].astype(float),
            "day_of_week": enriched["day_of_week"].astype(float),
            "is_off_hours": enriched["is_off_hours"].astype(float),
            "is_weekend": enriched["is_weekend"].astype(float),
            "is_external_ip": enriched["is_external_ip"].astype(float),
            "risk_score_num": enriched["risk_score_num"].astype(float),
            "user_rarity": enriched["user_rarity"].astype(float),
            "event_rarity": enriched["event_rarity"].astype(float),
            "ip_rarity": enriched["ip_rarity"].astype(float),
            "user_code": user_code,
            "event_code": event_code,
            "ip_code": ip_code,
        }
    )

    # Z-score standardization (zero mean, unit variance) without external dependencies
    std = feature_df.std(ddof=0).replace(0, 1.0)
    scaled_features = (feature_df - feature_df.mean()) / std

    return enriched, scaled_features
