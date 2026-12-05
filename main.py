from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"])

@app.get("/")
def home():
    return {"status": "ok", "message": "成功啦！"}

@app.get("/teams")
def teams():
    return ["曼城", "阿森纳", "利物浦"]

@app.post("/predict")
def predict():
    return {
        "probability": {"home": 0.5, "draw": 0.3, "away": 0.2},
        "recommend": True,
        "pick": "主胜"
    }
