"""
Stage 1: Forensic Log Collection (Synthetic Sample Log Generator)
Generates realistic digital forensic logs in CSV format containing normal user
activities as well as injected suspicious patterns, plus a small number of
duplicates and missing values to demonstrate the Data Preprocessing pipeline.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


NORMAL_USERS = [
    "rahul.singh",
    "ananya.sharma",
    "vikram.mehta",
    "priya.verma",
    "rohit.gupta",
    "neha.kapoor",
    "amit.kumar",
    "svc_backup",
]

INTERNAL_IPS = [
    "192.168.1.10",
    "192.168.1.14",
    "192.168.1.22",
    "192.168.1.35",
    "192.168.1.48",
    "10.0.0.12",
    "10.0.0.25",
    "10.0.0.41",
]

EXTERNAL_SUSPICIOUS_IPS = [
    "185.220.101.45",
    "45.155.205.233",
    "91.240.118.172",
    "103.85.24.19",
    "89.248.165.14",
]

NORMAL_EVENT_TYPES = [
    "Login Success",
    "Logout",
    "File Access",
    "Network Connection",
    "Login Failed",
    "USB Connected",
    "Archive Created",
]

NORMAL_EVENT_WEIGHTS = [0.26, 0.24, 0.26, 0.14, 0.05, 0.03, 0.02]


def generate_forensic_logs(
    num_normal: int = 450,
    num_anomalies: int = 45,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic forensic log dataset with normal and anomalous events."""
    rng = np.random.default_rng(seed)
    base_date = datetime(2026, 11, 1, 8, 0, 0)
    records = []

    # 1. Normal daytime corporate activities
    for i in range(num_normal):
        day_offset = int(rng.integers(0, 30))
        # Business hours: 08:00 to 18:59
        hour = int(rng.integers(8, 19))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        ts = base_date.replace(hour=hour, minute=minute, second=second) + timedelta(
            days=day_offset
        )

        user = str(rng.choice(NORMAL_USERS[:-1]))  # regular employees
        event_type = str(rng.choice(NORMAL_EVENT_TYPES, p=NORMAL_EVENT_WEIGHTS))
        ip_address = str(rng.choice(INTERNAL_IPS))

        if event_type in ("Login Success", "Logout", "File Access"):
            risk_level = str(rng.choice(["Low", "Medium"], p=[0.88, 0.12]))
        elif event_type == "Network Connection":
            risk_level = str(rng.choice(["Low", "Medium"], p=[0.75, 0.25]))
        else:
            risk_level = str(rng.choice(["Low", "Medium"], p=[0.60, 0.40]))

        details_map = {
            "Login Success": "Interactive workstation login via domain controller",
            "Logout": "User initiated session sign-off",
            "File Access": "Read access to shared department documents",
            "Network Connection": "Outbound HTTPS connection to internal portal",
            "Login Failed": "Single mistyped password attempt",
            "USB Connected": "Authorized encrypted flash drive mounted",
            "Archive Created": "Routine project folder compressed to ZIP",
        }

        records.append(
            {
                "event_id": f"EVT-{1000 + i}",
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "user": user,
                "event_type": event_type,
                "ip_address": ip_address,
                "risk_level": risk_level,
                "details": details_map[event_type],
            }
        )

    # 2. Injected suspicious / anomalous forensic patterns
    anomaly_templates = [
        # Off-hours data exfiltration via archive + USB
        (
            "Archive Created",
            "High",
            "Large compressed archive created from finance_records directory",
            True,
            False,
        ),
        (
            "USB Connected",
            "High",
            "Unregistered external USB mass storage device connected",
            True,
            False,
        ),
        # External brute-force login attempts
        (
            "Login Failed",
            "Critical",
            "Repeated failed SSH/RDP authentication attempts from external host",
            True,
            True,
        ),
        # Suspicious outbound network connection to external IP
        (
            "Network Connection",
            "Critical",
            "Unusual outbound data transfer on non-standard port 4444",
            True,
            True,
        ),
        # Off-hours sensitive file access (subtle: marked Medium risk to test AI vs Rules!)
        (
            "File Access",
            "Medium",
            "Accessed restricted credential vault and payroll database dump",
            True,
            True,
        ),
        # Privilege escalation
        (
            "Privilege Escalation",
            "Critical",
            "Unauthorized sudo/administrator group modification detected",
            True,
            False,
        ),
        # Service account interactive login from external IP (subtle Medium risk)
        (
            "Login Success",
            "Medium",
            "Service account interactive login from unrecognized external IP",
            True,
            True,
        ),
    ]

    for j in range(num_anomalies):
        template = anomaly_templates[j % len(anomaly_templates)]
        event_type, risk_level, details, off_hours, use_external_ip = template

        day_offset = int(rng.integers(0, 30))
        if off_hours:
            hour = int(rng.choice([0, 1, 2, 3, 4, 22, 23]))
        else:
            hour = int(rng.integers(9, 17))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        ts = base_date.replace(hour=hour, minute=minute, second=second) + timedelta(
            days=day_offset
        )

        if "Service account" in details:
            user = "svc_backup"
        elif j % 5 == 0:
            user = "admin_temp"
        else:
            user = str(rng.choice(NORMAL_USERS))

        ip_address = (
            str(rng.choice(EXTERNAL_SUSPICIOUS_IPS))
            if use_external_ip
            else str(rng.choice(INTERNAL_IPS))
        )

        records.append(
            {
                "event_id": f"EVT-{2000 + j}",
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "user": user,
                "event_type": event_type,
                "ip_address": ip_address,
                "risk_level": risk_level,
                "details": details,
            }
        )

    df = pd.DataFrame(records)

    # 3. Add a few realistic raw data imperfections (missing values & duplicates)
    #    so Stage 2 (Data Preprocessing) actively cleans them.
    df.loc[5, "user"] = np.nan
    df.loc[18, "ip_address"] = np.nan
    df.loc[42, "risk_level"] = np.nan

    # Append 5 exact duplicate rows
    duplicates = df.iloc[:5].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # Sort chronologically (keeping NaNs intact)
    df = df.sort_values(by="timestamp").reset_index(drop=True)
    return df


def save_sample_dataset(output_path: str = "data/sample_forensic_logs.csv") -> str:
    """Generate and save the sample forensic logs CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = generate_forensic_logs()
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = save_sample_dataset()
    print(f"Sample forensic logs successfully saved to: {path}")
