# Spend It Right — AI-Native Creator Campaign Co-Pilot
**EnCode 2027: Code to Innovate (E-Cell, IIT Guwahati × Live2.ai)**

An AI-native campaign planning co-pilot that converts a brand manager's plain-language goal and budget (e.g., *"Launching a sunscreen for college students with ₹10,00,000"*) into an explainable, interactive spending plan—without search filters or spreadsheets.

## System Architecture
Behind a single conversational planning interface, three specialist agents collaborate and resolve conflicts:
1. **Trend Scout:** Forecasts rising vs. fading content topics using 14-day vs. historical category view momentum.
2. **Influencer Intel (Custom-Trained ML):** Uses three LightGBM Quantile Regression models (alpha = 0.10, 0.50, 0.90) trained on chronological creator post data to predict expected median views alongside an **80% confidence interval**.
3. **Campaign Auditor:** Detects anomalous engagement spikes (`max_views / median_views > 8.0`) and flags potential metric volatility.

## Validation Summary (2,892 Future Holdout Posts)
- **Temporal Holdout Accuracy:** **40.30% MdAPE** (364,541 MAE) vs. **42.61% MdAPE** (412,643 MAE) for the creator recent rolling-average baseline.
- **80% Interval Calibration:** **73.72%** empirical coverage inside [P10, P90].

## How to Reproduce & Run
```bash
pip install pandas numpy scikit-learn lightgbm streamlit matplotlib openpyxl
python data/prepare_data.py
python models/train_and_eval.py
python models/generate_charts.py
python -m streamlit run app/main.py
```

*Note: All creator identifiers are strictly anonymized (`Creator_001`–`Creator_787`), and campaign pricing tiers in INR are explicitly labeled as simulated.*
