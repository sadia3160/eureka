import numpy as np
import joblib
from scipy.sparse import csr_matrix, hstack

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI(title="eureka")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]);

model = joblib.load(BASE_DIR / "xgb.joblib");
tfidf = joblib.load(BASE_DIR / "tfidf.joblib");
scalar = joblib.load(BASE_DIR / "scalar.joblib");

class ReqIngreds(BaseModel):
    ingredients_text : str

@app.post("/predict")
def prediction(payload: ReqIngreds):
    text = payload.ingredients_text.lower().strip()
    if not text:
        raise HTTPException(status_code="400", detail="Enter ingredients");

    x1 = tfidf.transform([text]);
    x2 = np.array([[len(text)]], dtype=float);
    x2 = csr_matrix(scalar.transform(x2));

    X = hstack([x1,x2]).tocsr();

    pred = int(model.predict(X)[0]);
    prob = float(model.predict_proba(X)[0][1]);

    return{
        "is_toxic":pred,
        "label":(
            "Harmful"
            if pred==1  
            else "No matched found"
        ),
        "proba":round(prob,4)
    }

if FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR),html=True),
        name="frontend"
    )

