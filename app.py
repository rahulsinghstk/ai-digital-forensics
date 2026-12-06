"""
Stage 6: Streamlit Web Dashboard — AI Digital Forensics
An AI-Based Digital Forensics Log Analysis and Investigation System

Submitted By: Rahul Singh (Roll No. 240919106170)
Program: Bachelor of Computer Applications (Cyber Security)
Department of Computer Applications, Institute of Management Studies, Noida
Session: 2026–2027
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_generator import save_sample_dataset
from src.preprocessor import load_and_preprocess_logs, extract_features
from src.anomaly_detector import (
    run_isolation_forest,
    run_rule_based_detection,
    compare_ai_vs_rules,
)
from src.result_analyzer import analyze_results


SAMPLE_DATA_PATH = os.path.join("data", "sample_forensic_logs.csv")


st.set_page_config(
    page_title="AI Digital Forensics | Log Analysis System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def run_full_pipeline(csv_bytes: bytes | None, contamination: float):
    """Execute Stages 1–5 of the AI Digital Forensics pipeline."""
    if csv_bytes is not None:
        from io import BytesIO

        raw_source = BytesIO(csv_bytes)
    else:
        if not os.path.exists(SAMPLE_DATA_PATH):
            save_sample_dataset(SAMPLE_DATA_PATH)
        raw_source = SAMPLE_DATA_PATH

    cleaned_df, prep_stats = load_and_preprocess_logs(raw_source)
    enriched_df, feature_matrix = extract_features(cleaned_df)
    scored_df = run_isolation_forest(
        enriched_df, feature_matrix, contamination=contamination
    )
    compared_df = run_rule_based_detection(scored_df)
    final_df = analyze_results(compared_df)
    comparison_stats = compare_ai_vs_rules(final_df)

    return final_df, prep_stats, comparison_stats


def main():
    # --- Header Banner ---
    st.title("🛡️ AI Digital Forensics")
    st.caption(
        "An AI-Based Digital Forensics Log Analysis and Investigation System "
        "| Isolation Forest Anomaly Detection"
    )

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("📂 Forensic Log Input")
        data_mode = st.radio(
            "Select Log Source",
            ["Built-in Sample Forensic Logs", "Upload Custom CSV File"],
            index=0,
        )

        uploaded_bytes = None
        if data_mode == "Upload Custom CSV File":
            uploaded_file = st.file_uploader(
                "Upload CSV Log File",
                type=["csv"],
                help="Required columns: timestamp, user, event_type, ip_address, risk_level",
            )
            if uploaded_file is not None:
                uploaded_bytes = uploaded_file.getvalue()
            else:
                st.info("Upload a CSV file or switch to the built-in sample dataset.")

        st.divider()
        st.header("🤖 Model Parameters")
        contamination = st.slider(
            "Expected Anomaly Rate (Contamination)",
            min_value=0.02,
            max_value=0.25,
            value=0.10,
            step=0.01,
            help="Proportion of suspicious events expected by Isolation Forest.",
        )

        st.divider()
        st.header("🎓 Project Info")
        st.markdown(
            "**Student:** Rahul Singh  \n"
            "**Roll No.:** 240919106170  \n"
            "**Course:** BCA (Cyber Security)  \n"
            "**Institute:** IMS Noida  \n"
            "**Session:** 2026–2027"
        )

    # --- Run Pipeline ---
    try:
        df, prep_stats, comp_stats = run_full_pipeline(uploaded_bytes, contamination)
    except Exception as exc:
        st.error(f"Error processing forensic logs: {exc}")
        st.stop()

    # --- Sidebar Investigation Filters ---
    with st.sidebar:
        st.divider()
        st.header("🔍 Investigation Filters")

        status_filter = st.selectbox(
            "Classification Status", ["All", "Suspicious", "Normal"], index=0
        )

        all_users = sorted(df["user"].unique().tolist())
        selected_users = st.multiselect("Filter by User", all_users, default=all_users)

        all_events = sorted(df["event_type"].unique().tolist())
        selected_events = st.multiselect(
            "Filter by Event Type", all_events, default=all_events
        )

        all_risks = ["Low", "Medium", "High", "Critical"]
        present_risks = [r for r in all_risks if r in df["risk_level"].unique()]
        selected_risks = st.multiselect(
            "Filter by Risk Level", present_risks, default=present_risks
        )

        ip_query = st.text_input(
            "Filter by IP Address (contains)",
            value="",
            placeholder="e.g., 185.220 or 192.168.1.10",
        ).strip()

    # --- Apply Filters ---
    filtered_df = df[
        df["user"].isin(selected_users)
        & df["event_type"].isin(selected_events)
        & df["risk_level"].isin(selected_risks)
    ].copy()

    if status_filter != "All":
        filtered_df = filtered_df[filtered_df["status"] == status_filter]

    if ip_query:
        filtered_df = filtered_df[
            filtered_df["ip_address"].str.contains(ip_query, case=False, na=False)
        ]

    # --- Top KPI Metrics ---
    total_events = len(filtered_df)
    suspicious_count = int((filtered_df["status"] == "Suspicious").sum())
    normal_count = total_events - suspicious_count
    susp_pct = (suspicious_count / total_events * 100) if total_events > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Forensic Events", f"{total_events:,}")
    col2.metric("Normal Events", f"{normal_count:,}")
    col3.metric(
        "Suspicious Events (AI)",
        f"{suspicious_count:,}",
        delta=f"{susp_pct:.1f}% of filtered",
        delta_color="inverse",
    )
    col4.metric(
        "Data Cleaned",
        f"{prep_stats['duplicates_removed']} dupes / {prep_stats['missing_values_handled']} NaNs",
    )

    st.divider()

    # --- Main Dashboard Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Overview & Visualizations",
            "🚨 Suspicious Events & Investigation",
            "⚖️ AI vs. Rule-Based Comparison",
            "📋 Full Analyzed Logs",
        ]
    )

    # TAB 1: Overview & Visualizations
    with tab1:
        if filtered_df.empty:
            st.warning("No forensic events match the current filter criteria.")
        else:
            c1, c2 = st.columns(2)

            with c1:
                st.subheader("Normal vs. Suspicious Classification")
                status_counts = (
                    filtered_df["status"]
                    .value_counts()
                    .reindex(["Normal", "Suspicious"], fill_value=0)
                )
                fig, ax = plt.subplots(figsize=(5, 3.5))
                colors = ["#2e7d32", "#c62828"]
                status_counts.plot(kind="bar", color=colors, ax=ax)
                ax.set_ylabel("Number of Events")
                ax.set_xlabel("")
                ax.tick_params(axis="x", rotation=0)
                for idx, val in enumerate(status_counts.values):
                    ax.text(idx, val + max(status_counts.values) * 0.02, str(val), ha="center")
                st.pyplot(fig, clear_figure=True)

            with c2:
                st.subheader("Suspicious Events by Event Type")
                susp_df = filtered_df[filtered_df["status"] == "Suspicious"]
                if susp_df.empty:
                    st.info("No suspicious events in current filter.")
                else:
                    ev_counts = susp_df["event_type"].value_counts()
                    fig2, ax2 = plt.subplots(figsize=(5, 3.5))
                    ev_counts.plot(kind="barh", color="#d84315", ax=ax2)
                    ax2.set_xlabel("Suspicious Event Count")
                    ax2.set_ylabel("")
                    ax2.invert_yaxis()
                    st.pyplot(fig2, clear_figure=True)

            c3, c4 = st.columns(2)

            with c3:
                st.subheader("Hourly Activity Distribution (Off-Hours Highlight)")
                hourly = (
                    filtered_df.groupby(["hour", "status"])
                    .size()
                    .unstack(fill_value=0)
                    .reindex(range(24), fill_value=0)
                )
                fig3, ax3 = plt.subplots(figsize=(5.5, 3.5))
                if "Normal" in hourly.columns:
                    ax3.bar(hourly.index, hourly["Normal"], label="Normal", color="#1976d2", alpha=0.8)
                if "Suspicious" in hourly.columns:
                    bottom = hourly["Normal"] if "Normal" in hourly.columns else 0
                    ax3.bar(
                        hourly.index,
                        hourly["Suspicious"],
                        bottom=bottom,
                        label="Suspicious",
                        color="#c62828",
                    )
                ax3.set_xlabel("Hour of Day (0–23)")
                ax3.set_ylabel("Event Count")
                ax3.legend()
                st.pyplot(fig3, clear_figure=True)

            with c4:
                st.subheader("Anomaly Score Distribution")
                fig4, ax4 = plt.subplots(figsize=(5.5, 3.5))
                normal_scores = filtered_df[filtered_df["status"] == "Normal"]["anomaly_score"]
                susp_scores = filtered_df[filtered_df["status"] == "Suspicious"]["anomaly_score"]
                if not normal_scores.empty:
                    ax4.hist(normal_scores, bins=20, alpha=0.7, label="Normal", color="#2e7d32")
                if not susp_scores.empty:
                    ax4.hist(susp_scores, bins=20, alpha=0.8, label="Suspicious", color="#c62828")
                ax4.set_xlabel("Normalized Anomaly Score (0 = Normal, 1 = Highly Anomalous)")
                ax4.set_ylabel("Frequency")
                ax4.legend()
                st.pyplot(fig4, clear_figure=True)

    # TAB 2: Suspicious Events & Investigation
    with tab2:
        susp_only = (
            filtered_df[filtered_df["status"] == "Suspicious"]
            .sort_values(by="anomaly_score", ascending=False)
            .reset_index(drop=True)
        )

        if susp_only.empty:
            st.success("No suspicious events detected under the current filters.")
        else:
            st.subheader(f"Flagged Suspicious Events ({len(susp_only)})")
            display_cols = [
                "event_id",
                "timestamp",
                "user",
                "event_type",
                "ip_address",
                "risk_level",
                "anomaly_score",
                "priority",
            ]
            st.dataframe(
                susp_only[display_cols],
                use_container_width=True,
                hide_index=True,
            )

            # Downloadable Investigation Report
            report_cols = display_cols + [
                "details",
                "flagging_reason",
                "investigation_steps",
            ]
            csv_report = susp_only[report_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Suspicious Events Investigation Report (CSV)",
                data=csv_report,
                file_name="forensic_investigation_report.csv",
                mime="text/csv",
            )

            st.divider()
            st.subheader("🔎 Detailed Event Forensic Inspector")

            options = [
                f"{row['event_id']} | {row['timestamp']} | {row['user']} | {row['event_type']} (Score: {row['anomaly_score']:.2f})"
                for _, row in susp_only.iterrows()
            ]
            selected_label = st.selectbox("Select a suspicious event to inspect:", options)
            selected_idx = options.index(selected_label)
            ev = susp_only.iloc[selected_idx]

            info_c1, info_c2, info_c3 = st.columns(3)
            info_c1.markdown(f"**Event ID:** `{ev['event_id']}`  \n**Timestamp:** `{ev['timestamp']}`")
            info_c2.markdown(f"**User:** `{ev['user']}`  \n**IP Address:** `{ev['ip_address']}`")
            info_c3.markdown(
                f"**Event Type:** `{ev['event_type']}`  \n"
                f"**Risk / Priority:** `{ev['risk_level']}` / `{ev['priority']}`  \n"
                f"**Anomaly Score:** `{ev['anomaly_score']:.4f}`"
            )

            st.info(f"**Log Details:** {ev['details']}")
            st.warning(f"**Reason for Flagging:** {ev['flagging_reason']}")
            st.success(f"**Recommended Investigation Steps (NIST SP 800-86):**\n\n{ev['investigation_steps']}")

    # TAB 3: AI vs. Rule-Based Comparison
    with tab3:
        st.subheader("Isolation Forest (AI) vs. Traditional Rule-Based Detection")
        st.markdown(
            "Traditional rule-based systems rely on fixed conditions (e.g., High/Critical risk tags, "
            "external failed logins, or off-hours USB connections). **Isolation Forest** learns the "
            "overall normal behavioral baseline and can catch **novel or subtle anomalies** that "
            "bypass static rules."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AI Flagged (Isolation Forest)", comp_stats["ai_suspicious"])
        m2.metric("Rule-Based Flagged", comp_stats["rule_suspicious"])
        m3.metric("Detected by Both", comp_stats["both_flagged"])
        m4.metric("Novel Anomalies Caught Only by AI", comp_stats["ai_only_flagged"])

        ai_only_df = df[(df["status"] == "Suspicious") & (df["rule_status"] == "Normal")]
        if not ai_only_df.empty:
            st.markdown("### 🧠 Suspicious Events Caught by AI That Static Rules Missed")
            st.dataframe(
                ai_only_df[
                    [
                        "event_id",
                        "timestamp",
                        "user",
                        "event_type",
                        "ip_address",
                        "risk_level",
                        "anomaly_score",
                        "flagging_reason",
                    ]
                ].sort_values(by="anomaly_score", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("All AI-flagged events were also caught by fixed rules at the current contamination threshold.")

    # TAB 4: Full Analyzed Logs & Pipeline Details
    with tab4:
        st.subheader("Full Filtered Forensic Log Dataset")
        st.dataframe(
            filtered_df[
                [
                    "event_id",
                    "timestamp",
                    "user",
                    "event_type",
                    "ip_address",
                    "risk_level",
                    "anomaly_score",
                    "status",
                    "rule_status",
                    "priority",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("⚙️ Preprocessing & Methodology Summary (Stages 1–7)"):
            st.json(prep_stats)
            st.markdown(
                """
                1. **Forensic Log Collection:** Loaded CSV logs with timestamps, users, event types, IPs, and risk levels.
                2. **Data Preprocessing:** Removed duplicates, imputed missing values, and standardized timestamps.
                3. **Feature Extraction:** Extracted temporal features (hour, day of week, off-hours, weekend), external IP indicators, ordinal risk levels, and rarity encodings.
                4. **Anomaly Detection:** Applied scikit-learn `IsolationForest` to compute anomaly scores and classify Normal vs. Suspicious events.
                5. **Result Analysis:** Generated human-readable flagging explanations, triage priorities, and NIST SP 800-86 investigation steps.
                6. **Dashboard Visualization:** Interactive Streamlit interface with multi-attribute filters and charts.
                7. **Testing & Evaluation:** Automated unit and pipeline tests verify end-to-end accuracy (`python -m unittest discover -s tests`).
                """
            )


if __name__ == "__main__":
    main()
