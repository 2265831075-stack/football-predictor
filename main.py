from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def home():
    return {"status": "ok", "message": "success"}

@app.get("/teams")
def teams():
    return ["Arsenal", "Chelsea", "Liverpool", "Man City", "Man United"]

@app.post("/predict")
def predict():
    return {
        "match": {"home": "Arsenal", "away": "Chelsea"},
        "probability": {"home": 0.5, "draw": 0.3, "away": 0.2},
        "adjusted": {"home": 0.5, "draw": 0.3, "away": 0.2},
        "soft_note": "",
        "goals": {"lambda_home": 1.5, "lambda_away": 1.0, "p_over25": 0.5, "scores": [{"h":1,"a":0,"p":0.15}]},
        "recommend": True, "pick": "主胜", "confidence": 0.5, "margin": 0.2
    }
