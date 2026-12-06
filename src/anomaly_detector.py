"""
Stage 4: Anomaly Detection (Isolation Forest + Traditional Rule-Based Comparison)
Applies scikit-learn's Isolation Forest algorithm to assign anomaly scores and
classify events as Normal or Suspicious, and compares results against a traditional
fixed-rule log analysis baseline.
"""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def run_isolation_forest(
    enriched_df: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    contamination: float = 0.10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Train and apply Isolation Forest on the numerical feature matrix.

    Adds:
        - raw_decision_score: Raw sklearn decision_function value (lower = more anomalous)
        - anomaly_score: Normalized score in [0.0, 1.0] (higher = more suspicious)
        - status: 'Suspicious' or 'Normal'
    """
    result = enriched_df.copy()

    # Clamp contamination to valid sklearn range (0, 0.5]
    safe_contamination = float(np.clip(contamination, 0.01, 0.50))

    model = IsolationForest(
        n_estimators=150,
        contamination=safe_contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    predictions = model.fit_predict(feature_matrix)
    raw_scores = model.decision_function(feature_matrix)

    # Convert decision_function (higher = more normal) to intuitive [0, 1] anomaly score (higher = more suspicious)
    inverted = -raw_scores
    min_val, max_val = float(inverted.min()), float(inverted.max())
    if max_val - min_val > 1e-9:
        normalized_score = (inverted - min_val) / (max_val - min_val)
    else:
        normalized_score = np.zeros_like(inverted)

    result["raw_decision_score"] = np.round(raw_scores, 4)
    result["anomaly_score"] = np.round(normalized_score, 4)
    result["status"] = np.where(predictions == -1, "Suspicious", "Normal")
    return result


def run_rule_based_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Traditional Rule-Based Log Analysis baseline for comparison with AI detection.
    Applies fixed heuristic rules commonly used in legacy SIEM systems.
    """
    result = df.copy()
    rule_reasons = []

    for _, row in result.iterrows():
        triggered = []
        if row["risk_level"] in ("High", "Critical"):
            triggered.append("High/Critical risk tag")
        if row["event_type"] == "Login Failed" and row.get("is_external_ip", 0) == 1:
            triggered.append("External failed login")
        if row["event_type"] == "USB Connected" and row.get("is_off_hours", 0) == 1:
            triggered.append("Off-hours USB connection")

        if triggered:
            rule_reasons.append("; ".join(triggered))
        else:
            rule_reasons.append("No fixed rule triggered")

    result["rule_reason"] = rule_reasons
    result["rule_status"] = np.where(
        result["rule_reason"] != "No fixed rule triggered", "Suspicious", "Normal"
    )
    return result


def compare_ai_vs_rules(df: pd.DataFrame) -> Dict[str, int]:
    """Compute comparative statistics between Isolation Forest (AI) and Rule-Based analysis."""
    ai_susp = df["status"] == "Suspicious"
    rule_susp = df["rule_status"] == "Suspicious"

    return {
        "total_events": int(len(df)),
        "ai_suspicious": int(ai_susp.sum()),
        "rule_suspicious": int(rule_susp.sum()),
        "both_flagged": int((ai_susp & rule_susp).sum()),
        "ai_only_flagged": int((ai_susp & ~rule_susp).sum()),
        "rule_only_flagged": int((~ai_susp & rule_susp).sum()),
        "both_normal": int((~ai_susp & ~rule_susp).sum()),
    }
