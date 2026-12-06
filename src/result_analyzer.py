"""
Stage 5: Result Analysis and Digital Investigation Support
Generates human-readable reasons for flagging suspicious events, assigns triage
priority levels, and provides recommended forensic investigation steps aligned
with NIST SP 800-86 guidelines.
"""

from __future__ import annotations

import pandas as pd


INVESTIGATION_PLAYBOOK = {
    "Login Failed": (
        "1. Inspect authentication logs for brute-force or credential-stuffing patterns. "
        "2. Check source IP reputation and geolocation. "
        "3. Verify whether the targeted account has MFA enabled and enforce lockout if needed."
    ),
    "Login Success": (
        "1. Confirm with the account owner if the login was legitimate. "
        "2. Review active session tokens and subsequent commands executed during the session. "
        "3. Rotate credentials immediately if unauthorized access is confirmed."
    ),
    "USB Connected": (
        "1. Inspect OS device logs (Windows Registry USBSTOR / Linux udev) for device serial ID. "
        "2. Check file-transfer and shellbag artifacts created during the mount window. "
        "3. Verify endpoint DLP policy compliance and interview the workstation user."
    ),
    "Archive Created": (
        "1. Locate the created archive and compute its SHA-256 hash to preserve forensic integrity. "
        "2. Inspect archive contents for sensitive or restricted files. "
        "3. Correlate with outbound network connections or removable media activity for exfiltration."
    ),
    "File Access": (
        "1. Review file-system access control lists (ACLs) and MACB timestamps. "
        "2. Determine whether the accessed files contain confidential or credential data. "
        "3. Cross-check user role permissions against least-privilege policies."
    ),
    "Network Connection": (
        "1. Capture and analyze destination IP, port, DNS queries, and payload volume. "
        "2. Check destination IP against threat intelligence feeds (C2 / Tor exit nodes). "
        "3. Isolate the host if unauthorized data exfiltration or beaconing is suspected."
    ),
    "Privilege Escalation": (
        "1. Audit sudoers, Administrator group changes, and scheduled tasks/cron jobs. "
        "2. Capture volatile memory (RAM) and running process trees for persistence mechanisms. "
        "3. Revoke elevated privileges and initiate formal incident response escalation."
    ),
}

DEFAULT_INVESTIGATION_STEPS = (
    "1. Preserve the raw log entry and surrounding timeline window (NIST SP 800-86). "
    "2. Correlate the user, source IP, and host activity across adjacent system logs. "
    "3. Escalate to the Incident Response team if unauthorized behavior is confirmed."
)


def _build_flagging_reason(row: pd.Series) -> str:
    """Construct a clear, evidence-backed explanation for why an event was flagged."""
    if row["status"] != "Suspicious":
        return "Within normal baseline behavior pattern."

    reasons = []
    if row.get("is_off_hours", 0) == 1:
        reasons.append(f"Off-hours activity (hour {int(row['hour']):02d}:00)")
    if row.get("is_external_ip", 0) == 1:
        reasons.append(f"External/unrecognized IP address ({row['ip_address']})")
    if row.get("risk_level") in ("High", "Critical"):
        reasons.append(f"{row['risk_level']} risk severity")
    if row.get("event_rarity", 0.0) >= 0.90:
        reasons.append(f"Rare event type ({row['event_type']})")
    if row.get("user_rarity", 0.0) >= 0.95:
        reasons.append(f"Unusual/low-frequency user ({row['user']})")
    if row.get("ip_rarity", 0.0) >= 0.96:
        reasons.append("Rarely observed source IP")

    if not reasons:
        reasons.append(
            f"Multi-feature behavioral deviation detected by Isolation Forest (score: {row['anomaly_score']:.2f})"
        )
    return "; ".join(reasons)


def _assign_priority(row: pd.Series) -> str:
    """Assign an investigation triage priority level."""
    if row["status"] != "Suspicious":
        return "Normal"
    score = float(row["anomaly_score"])
    risk = str(row["risk_level"])
    if risk == "Critical" or score >= 0.80:
        return "P1 - Critical"
    if risk == "High" or score >= 0.60:
        return "P2 - High"
    return "P3 - Medium"


def analyze_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich scored forensic events with:
        - priority: Triage priority (P1 - Critical, P2 - High, P3 - Medium, Normal)
        - flagging_reason: Why the event was classified as suspicious
        - investigation_steps: Recommended forensic investigation steps
    """
    analyzed = df.copy()
    analyzed["priority"] = analyzed.apply(_assign_priority, axis=1)
    analyzed["flagging_reason"] = analyzed.apply(_build_flagging_reason, axis=1)
    analyzed["investigation_steps"] = analyzed.apply(
        lambda r: INVESTIGATION_PLAYBOOK.get(
            r["event_type"], DEFAULT_INVESTIGATION_STEPS
        )
        if r["status"] == "Suspicious"
        else "No immediate investigation required.",
        axis=1,
    )
    return analyzed
