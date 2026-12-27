import io, os, threading, webbrowser, socket
import numpy as np, pandas as pd, uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI()

def read(raw, name):
    b = io.BytesIO(raw); n = name.lower()
    if n.endswith((".xlsx", ".xls")): return pd.read_excel(b)
    if n.endswith(".json"): return pd.read_json(b)
    if n.endswith(".parquet"): return pd.read_parquet(b)
    return pd.read_csv(b, sep=None, engine="python")

def analyze(df):
    df.columns = [str(c).strip() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    if len(df) > 50000: df = df.sample(50000, random_state=1)
    df = df.reset_index(drop=True)
    label = next((c for c in df.columns if c.lower() in ("label","class","attack","attack_cat","target")), None)
    X = df.drop(columns=[label] if label else [])
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]): X[c] = pd.factorize(X[c])[0]
    if len(df) < 20 or not X.shape[1]: raise ValueError("min 20 rows")
    X = X.fillna(X.median()).fillna(0).to_numpy(float)
    out = {"rows": len(df), "features": X.shape[1], "mode": "anomaly", "metrics": None}
    y = df[label].astype(str).str.strip() if label else None
    if label and 1 < y.nunique() <= 50 and y.value_counts().min() >= 2:
        tr, te = train_test_split(np.arange(len(df)), test_size=.25, random_state=1, stratify=y)
        sc = StandardScaler().fit(X[tr])
        m = MLPClassifier((64, 32), max_iter=200, early_stopping=len(tr) > 500, random_state=1).fit(sc.transform(X[tr]), y.iloc[tr])
        p = m.predict(sc.transform(X[te])); classes = sorted(y.unique())
        pr, rc, f1, _ = precision_recall_fscore_support(y.iloc[te], p, average="weighted", zero_division=0)
        out.update(mode="neural", metrics=dict(accuracy=accuracy_score(y.iloc[te], p), precision=pr, recall=rc, f1=f1),
                   classes=classes, matrix=confusion_matrix(y.iloc[te], p, labels=classes).tolist())
        proba = m.predict_proba(sc.transform(X[te]))
        preds = pd.DataFrame({"row": te + 1, "verdict": p, "score": proba.max(1)})
    else:
        f = IsolationForest(random_state=1).fit(X)
        s = -f.score_samples(X); flag = f.predict(X) == -1
        preds = pd.DataFrame({"row": np.arange(len(df)) + 1, "verdict": np.where(flag, "ANOMALY", "NORMAL"), "score": s})
    safe = preds.verdict.str.lower().isin(["benign", "normal", "0"])
    out["counts"] = preds.verdict.value_counts().to_dict()
    out["threats"] = int((~safe).sum()); out["tested"] = len(preds)
    out["alerts"] = preds[~safe].sort_values("score", ascending=False).head(100).to_dict("records")
    return out

@app.get("/")
def home(): return FileResponse(os.path.join(HERE, "index.html"))

@app.get("/api/sample")
def sample(): return analyze(pd.read_csv(os.path.join(HERE, "..", "data", "test_traffic.csv")))

@app.post("/api/analyze")
async def upload(req: Request, name: str = "data.csv"):
    try: return analyze(read(await req.body(), name))
    except Exception as e: raise HTTPException(400, str(e)[:200])

@app.post("/api/quit")
def quit_app(): threading.Timer(.5, os._exit, [0]).start(); return {}

if __name__ == "__main__":
    url = "http://127.0.0.1:8765"
    if socket.socket().connect_ex(("127.0.0.1", 8765)) == 0: webbrowser.open(url)
    else:
        threading.Timer(1.5, webbrowser.open, [url]).start()
        uvicorn.run(app, host="127.0.0.1", port=8765, log_config=None)
