import torch, pickle, numpy as np, os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import SessionLocal, StockPrice
import torch.nn as nn

SAVED_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models")
LOOKBACK=60; HORIZON=5; HIDDEN_SIZE=64; NUM_LAYERS=2

class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=5, dropout=0.2):
        super().__init__()
        self.hidden_size=hidden_size; self.num_layers=num_layers
        self.lstm=nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers>1 else 0)
        self.dropout=nn.Dropout(dropout); self.fc=nn.Linear(hidden_size, output_size)
    def forward(self, x):
        b=x.size(0)
        h0=torch.zeros(self.num_layers,b,self.hidden_size).to(x.device)
        c0=torch.zeros(self.num_layers,b,self.hidden_size).to(x.device)
        out,_=self.lstm(x,(h0,c0)); last=out[:,-1,:]
        return self.fc(self.dropout(last))

def get_price_forecast(symbol: str) -> dict:
    mp=os.path.join(SAVED_MODELS_DIR,f"{symbol}_lstm.pt")
    sp=os.path.join(SAVED_MODELS_DIR,f"{symbol}_scaler.pkl")
    if not os.path.exists(mp):
        return {"error": f"No trained LSTM for {symbol}. Copy saved_models/ from week3."}
    model=StockLSTM(1,HIDDEN_SIZE,NUM_LAYERS,HORIZON)
    model.load_state_dict(torch.load(mp,map_location="cpu")); model.eval()
    with open(sp,"rb") as f: scaler=pickle.load(f)
    session=SessionLocal()
    try:
        rows=(session.query(StockPrice.date,StockPrice.close)
              .filter(StockPrice.symbol==symbol)
              .order_by(StockPrice.date.desc()).limit(LOOKBACK).all())
    finally: session.close()
    if len(rows)<LOOKBACK: return {"error":f"Need {LOOKBACK} days data"}
    prices=np.array([r.close for r in reversed(rows)]).reshape(-1,1)
    last_date=rows[0].date; last_price=float(rows[0].close)
    scaled=scaler.transform(prices).flatten()
    inp=torch.FloatTensor(scaled).reshape(1,LOOKBACK,1)
    with torch.no_grad(): pred=model(inp).numpy().flatten()
    predicted=[round(float(p),2) for p in scaler.inverse_transform(pred.reshape(-1,1)).flatten()]
    avg=sum(predicted)/len(predicted)
    return {"symbol":symbol,"last_known_price":last_price,"last_known_date":last_date,
            "predicted_day1":predicted[0],"predicted_day2":predicted[1],
            "predicted_day3":predicted[2],"predicted_day4":predicted[3],
            "predicted_day5":predicted[4],
            "trend":"UPWARD" if avg>last_price else "DOWNWARD",
            "expected_change_pct":round((predicted[-1]-last_price)/last_price*100,2)}

def get_risk_score(symbol: str) -> dict:
    import pandas as pd, xgboost as xgb, shap
    mp=os.path.join(SAVED_MODELS_DIR,"risk_scorer.json")
    cp=os.path.join(SAVED_MODELS_DIR,"risk_scorer_columns.pkl")
    if not os.path.exists(mp): return {"error":"No risk model. Copy saved_models/ from week3."}
    model=xgb.XGBRegressor(); model.load_model(mp)
    with open(cp,"rb") as f: cols=pickle.load(f)
    session=SessionLocal()
    try:
        rows=(session.query(StockPrice.close).filter(StockPrice.symbol==symbol)
              .order_by(StockPrice.date.asc()).all())
    finally: session.close()
    if len(rows)<30: return {"error":"Not enough data"}
    prices=np.array([r.close for r in rows])
    returns=pd.Series(prices).pct_change().dropna()
    cummax=pd.Series(prices).cummax()
    drawdown=((pd.Series(prices)-cummax)/cummax).min()
    features=pd.DataFrame([{"daily_return_std":returns.std(),
        "max_drawdown":abs(drawdown),"avg_daily_return":returns.mean(),
        "price_range_pct":(prices.max()-prices.min())/prices.min(),
        "recent_volatility":returns.tail(20).std(),
        "momentum_20d":(prices[-1]-prices[-20])/prices[-20] if len(prices)>=20 else 0}])[cols]
    risk=round(float(min(max(model.predict(features)[0],0),100)),1)
    explainer=shap.Explainer(model); sv=explainer(features)
    contribs={c:round(float(v),3) for c,v in zip(cols,sv.values[0])}
    top=max(contribs,key=lambda k:abs(contribs[k]))
    level="LOW" if risk<30 else ("MEDIUM" if risk<60 else "HIGH")
    return {"symbol":symbol,"risk_score":risk,"risk_level":level,
            "top_risk_factor":top,"shap_contributions":contribs}
