# FinSight AI — Week 3: ML Models (LSTM + XGBoost Risk Scorer)

## Overview — Part 1, 2, 3

**Part 1 — LSTM Price Predictor**
Predicts the next 5 days of closing prices using the last 60 days of history.

**Part 2 — XGBoost Risk Scorer**
Scores each stock 0-100 on investment risk, with SHAP explainability.

**Part 3 — Evaluation + MLflow**
Measures how good the LSTM actually is (RMSE, MAE, MAPE, directional accuracy)
and tracks every training run in MLflow.

---

## Folder structure

```
week3/
├── db/
│   └── database.py              # same schema as Week 2
├── models/
│   ├── lstm_model.py             # PART 1: LSTM architecture
│   ├── train_lstm.py             # PART 1: training script
│   ├── predict_lstm.py           # PART 1: prediction script
│   ├── risk_scorer.py            # PART 2: XGBoost + SHAP
│   ├── evaluate.py               # PART 3: evaluation metrics
│   └── train_with_mlflow.py      # PART 3: MLflow-tracked training
├── utils/
│   └── data_prep.py              # shared: DB → sliding window sequences
├── saved_models/                 # trained models land here
└── requirements-week3.txt
```

---

## IMPORTANT: before running anything

Copy your real `finsight.db` (from Week 2) into `week3/db/finsight.db`.
All scripts read from that exact path.

```
cp /path/to/your/finsight.db week3/db/finsight.db
```

---

## Setup

```
pip install -r requirements-week3.txt
```

---

## Run order

**1. Train all LSTM models (Part 1)**
```
python models/train_lstm.py
```
This trains a separate LSTM for each of your 14 stocks and saves them
to `saved_models/`. Takes about 3-5 minutes total on a normal laptop (CPU).

**2. Predict future prices for any stock**
```
python models/predict_lstm.py INFY.NS
```

**3. Train the risk scorer (Part 2)**
```
python models/risk_scorer.py
```
Trains XGBoost on risk features and prints a SHAP explanation example.

**4. Evaluate your LSTM models (Part 3)**
```
python models/evaluate.py
```
Prints RMSE, MAE, MAPE, and directional accuracy for every stock.

**5. (Optional) Train with MLflow tracking**
```
python models/train_with_mlflow.py
```
Same as step 1, but logs everything to MLflow. Then run:
```
mlflow ui
```
and open http://localhost:5000 to see your experiment dashboard.

---

## What "good" results look like

| Metric | Good | Okay | Needs more data/epochs |
|---|---|---|---|
| MAPE | < 5% | 5-10% | > 10% |
| Directional Accuracy | > 60% | 50-60% | < 50% |

With ~250 days of data per stock (which you have), expect MAPE in the
5-12% range and directional accuracy around 50-60%. This is normal —
stock prices are genuinely hard to predict. What matters for your demo
is that the pipeline works end-to-end and is properly evaluated, not
that it beats the market.

---

## Notes on the risk scorer

The risk score (0-100) is computed from a transparent, explainable
formula based on volatility, drawdown, and momentum — then XGBoost
is trained to reproduce that score from the underlying features.
This means:
- You can explain exactly what "risk" means in your project (no black box)
- SHAP values show which factor drove each stock's score
- It's a legitimate, common pattern in fintech ML: heuristic scoring,
  validated and made reusable through a trained model
