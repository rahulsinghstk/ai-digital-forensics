# AI Digital Forensics
### An AI-Based Digital Forensics Log Analysis and Investigation System

**Submitted By:** Rahul Singh (Roll No. `240919106170`)  
**Program:** Bachelor of Computer Applications (Cyber Security)  
**Department:** Department of Computer Applications, Institute of Management Studies, Noida  
**Session:** 2026–2027  

---

## Overview
**AI Digital Forensics** is a Python and Streamlit prototype that automates initial digital forensic log analysis using the **Isolation Forest** unsupervised machine-learning algorithm. It ingests forensic logs in CSV format, cleans and encodes event features, assigns an anomaly score to every event, classifies activities as **Normal** or **Suspicious**, compares AI detection against traditional fixed-rule analysis, and guides investigators with clear **flagging reasons** and **NIST SP 800-86 investigation steps**.

## Project Structure
```text
ai_digital_forensics/
├── app.py                        # Stage 6: Interactive Streamlit Web Dashboard
├── requirements.txt              # Python package dependencies
├── README.md                     # Project documentation & setup guide
├── data/
│   └── sample_forensic_logs.csv  # Stage 1: Sample forensic CSV dataset (500 rows)
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # Stage 1: Synthetic forensic log generator
│   ├── preprocessor.py           # Stage 2 & 3: Data preprocessing & feature extraction
│   ├── anomaly_detector.py       # Stage 4: Isolation Forest & Rule-Based comparison
│   └── result_analyzer.py        # Stage 5: Flagging reasons, priority & investigation steps
└── tests/
    └── test_pipeline.py          # Stage 7: Automated unit & integration tests
```

## Quick Start (How to Run)

### 1. Prerequisites
- Python 3.9 or higher installed on your machine.

### 2. Install Dependencies
Open a terminal inside the `ai_digital_forensics` folder and run:
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Web Dashboard
```bash
streamlit run app.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

### 4. Run Automated Tests (Stage 7: Testing & Evaluation)
```bash
python -m unittest discover -s tests -v
```

### 5. Regenerate Sample Logs (Optional)
```bash
python src/data_generator.py
```

## Key Features Mapped to the Synopsis
1. **Forensic Log Collection:** Supports both the built-in realistic 500-event sample CSV and uploading custom forensic CSV files (`timestamp`, `user`, `event_type`, `ip_address`, `risk_level`, optional `details`).
2. **Data Preprocessing:** Automatically removes duplicate records, handles missing values, and normalizes timestamps and text fields.
3. **Feature Extraction:** Extracts temporal behavioral features (`hour`, `day_of_week`, `is_off_hours`, `is_weekend`), external IP detection, risk score encoding, and user/IP/event rarity scores.
4. **Anomaly Detection (Isolation Forest):** Uses `scikit-learn`'s `IsolationForest` with an interactive contamination slider to compute normalized `[0.0–1.0]` anomaly scores.
5. **Result Analysis & Investigation Support:** Explains *why* each suspicious event was flagged, assigns triage priorities (`P1 - Critical`, `P2 - High`, `P3 - Medium`), provides tailored investigation steps aligned with NIST SP 800-86, and allows exporting a CSV investigation report.
6. **AI vs. Rule-Based Comparison:** Highlights novel/subtle anomalies caught by Isolation Forest that traditional static SIEM rules miss.
7. **Streamlit Dashboard:** Displays KPI summaries, interactive filters (User, Event Type, Risk Level, IP Address, Status), and visual charts (classification breakdown, suspicious event types, hourly timeline, anomaly score distribution).

## References
- Casey, E. (2011). *Digital Evidence and Computer Crime: Forensic Science, Computers, and the Internet* (3rd ed.). Academic Press.
- Carrier, B. (2005). *File System Forensic Analysis*. Addison-Wesley Professional.
- NIST Special Publication 800-86: *Guide to Integrating Forensic Techniques into Incident Response*.
- Scikit-learn, Pandas, Matplotlib, and Streamlit official documentation.
