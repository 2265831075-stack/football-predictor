import os, io, json, pickle
import numpy as np, pandas as pd, requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from scipy.stats import poisson
import xgboost as xgb

app = FastAPI(title="Football Predictor")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE = {"ready": False, "model": None, "df": None, "teams": []}

# ---------- 数据 ----------
FD = {"PL":"E0","PD":"SP1","SA":"I1","BL1":"D1","FL1":"F1"}

def download_data():
    frames=[]
    for lg,code in FD.items():
        for s in [2021,2022,2023,2024]:
            yy=f"{s%100:02d}{(s+1)%100:02d}"
            url=f"https://www.football-data.co.uk/mmz4281/{yy}/{code}.csv"
            try:
                r=requests.get(url,timeout=20)
                if r.status_code!=200: continue
                d=pd.read_csv(io.StringIO(r.text),encoding="latin-1")
                d.columns=[c.strip() for c in d.columns]
                if not {"Date","HomeTeam","AwayTeam","FTHG","FTAG"}.issubset(d.columns): continue
                out=pd.DataFrame({
                    "date":pd.to_datetime(d["Date"],dayfirst=True,errors="coerce").dt.strftime("%Y-%m-%d"),
                    "home":d["HomeTeam"],"away":d["AwayTeam"],
                    "home_goals":pd.to_numeric(d["FTHG"],errors="coerce"),
                    "away_goals":pd.to_numeric(d["FTAG"],errors="coerce"),
                    "league":lg,
                    "prob_h":1/pd.to_numeric(d.get("AvgH",d.get("B365H")),errors="coerce"),
                    "prob_d":1/pd.to_numeric(d.get("AvgD",d.get("B365D")),errors="coerce"),
                    "prob_a":1/pd.to_numeric(d.get("AvgA",d.get("B365A")),errors="coerce"),
                })
                frames.append(out)
            except Exception as e:
                print("dl err",lg,s,e)
    df=pd.concat(frames,ignore_index=True).dropna(subset=["date","home_goals","away_goals"])
    s=df[["prob_h","prob_d","prob_a"]].sum(axis=1)
    for c in ["prob_h","prob_d","prob_a"]:
        df[c]=df[c]/s
    return df.sort_values("date").reset_index(drop=True)

# ---------- 特征 ----------
def compute_elo(df):
    elo={}; ph=[];pa=[]
    for _,r in df.iterrows():
        h,a=r["home"],r["away"]; eh=elo.get(h,1500); ea=elo.get(a,1500)
        ph.append(eh);pa.append(ea)
        exp=1/(1+10**((ea-(eh+60))/400))
        s=1.0 if r["home_goals"]>r["away_goals"] else (0.0 if r["home_goals"]<r["away_goals"] else 0.5)
        gd=abs(r["home_goals"]-r["away_goals"]); mult=1.0 if gd<=1 else (1.5 if gd==2 else 1.75)
        d=20*mult*(s-exp); elo[h]=eh+d; elo[a]=ea-d
    df["elo_home_pre"]=ph; df["elo_away_pre"]=pa
    df["elo_diff"]=df["elo_home_pre"]-df["elo_away_pre"]
    return df, elo

def add_form(df,w=5):
    from collections import defaultdict,deque
    hist=defaultdict(lambda:deque(maxlen=w))
    cols=["home_gf_5","home_ga_5","away_gf_5","away_ga_5","home_winrate_5","away_winrate_5"]
    buf={c:[] for c in cols}
    for _,r in df.iterrows():
        h,a=r["home"],r["away"]
        def agg(t):
            g=hist[t]
            if not g: return (1.3,1.3,0.33)
            return (sum(x[0] for x in g)/len(g),sum(x[1] for x in g)/len(g),sum(x[2] for x in g)/len(g))
        hg,hga,hwr=agg(h); ag,aga,awr=agg(a)
        buf["home_gf_5"].append(hg);buf["home_ga_5"].append(hga);buf["home_winrate_5"].append(hwr)
        buf["away_gf_5"].append(ag);buf["away_ga_5"].append(aga);buf["away_winrate_5"].append(awr)
        hgo,ago=r["home_goals"],r["away_goals"]
        hist[h].append((hgo,ago,1.0 if hgo>ago else (0.5 if hgo==ago else 0.0)))
        hist[a].append((ago,hgo,1.0 if ago>hgo else (0.5 if ago==hgo else 0.0)))
    for c in cols: df[c]=buf[c]
    df["gf_diff"]=df["home_gf_5"]-df["away_gf_5"]
    df["ga_diff"]=df["home_ga_5"]-df["away_ga_5"]
    return df

FEATURES=["elo_diff","elo_home_pre","elo_away_pre","home_gf_5","home_ga_5",
          "away_gf_5","away_ga_5","home_winrate_5","away_winrate_5",
          "gf_diff","ga_diff","prob_h","prob_d","prob_a"]

def build(df):
    df,elo=compute_elo(df); df=add_form(df)
    df["result"]=df.apply(lambda r:0 if r["home_goals"]>r["away_goals"] else (1 if r["home_goals"]==r["away_goals"] else 2),axis=1)
    for c in ["prob_h","prob_d","prob_a"]:
        df[c]=df[c].fillna(df[c].median())
    return df,elo

# ---------- 泊松 ----------
def poisson_pred(row,avg=1.35):
    ha=row["home_gf_5"]/avg; hd=row["home_ga_5"]/avg
    aa=row["away_gf_5"]/avg; ad=row["away_ga_5"]/avg
    lh=max(ha*ad*avg*1.1,0.2); la=max(aa*hd*avg*0.95,0.2)
    m=8; ph=poisson.pmf(np.arange(m+1),lh); pa=poisson.pmf(np.arange(m+1),la)
    mat=np.outer(ph,pa)
    p_home=sum(mat[i,j] for i in range(m+1) for j in range(m+1) if i>j)
    p_draw=sum(mat[i,i] for i in range(m+1))
    p_away=1-p_home-p_draw
    over=sum(mat[i,j] for i in range(m+1) for j in range(m+1) if i+j>=3)
    scores=sorted([(i,j,round(mat[i,j],3)) for i in range(5) for j in range(5)],key=lambda x:-x[2])[:3]
    return {"lh":round(lh,2),"la":round(la,2),"p_home":p_home,"p_draw":p_draw,"p_away":p_away,"over25":over,"scores":scores}

# ---------- 初始化 ----------
@app.on_event("startup")
def startup():
    print("downloading data...")
    raw=download_data()
    print(f"got {len(raw)} matches, building features...")
    df,elo=build(raw)
    tr=df.iloc[:int(len(df)*0.85)]
    print("training xgboost...")
    model=xgb.XGBClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,
        subsample=0.8,colsample_bytree=0.8,objective="multi:softprob",num_class=3,
        eval_metric="mlogloss",tree_method="hist",random_state=42)
    model.fit(tr[FEATURES],tr["result"])
    STATE.update(ready=True,model=model,df=df,elo=elo,teams=sorted(set(df["home"])|set(df["away"])))
    print("ready!")

class Soft(BaseModel):
    friendly_relation:float=0; relegation_help:float=0; revenge:float=0; derby:float=0
    manager_conflict:float=0; dressing_room:float=0; star_unhappy:float=0
    media_distraction:float=0; motivation:float=0; fixture_congestion:float=0; travel_fatigue:float=0
    notes:str=""; source_confidence:float=0.5

class Req(BaseModel):
    home:str; away:str; soft:Optional[Soft]=None

@app.get("/")
def root(): return {"status":"ok","ready":STATE["ready"],"matches":len(STATE["df"]) if STATE["df"] is not None else 0}

@app.get("/teams")
def teams(): return STATE["teams"]

@app.post("/predict")
def predict(req:Req):
    if not STATE["ready"]: return {"error":"模型初始化中，请稍等1分钟再试"}
    df=STATE["df"]; model=STATE["model"]
    hh=df[(df["home"]==req.home)|(df["away"]==req.home)].tail(1)
    aa=df[(df["home"]==req.away)|(df["away"]==req.away)].tail(1)
    if len(hh)==0 or len(aa)==0: return {"error":"队伍未找到，请从列表选择"}
    h=hh.iloc[0]; a=aa.iloc[0]
    def stat(row,team,side):
        if row["home"]==team: return row["home_gf_5"],row["home_ga_5"],row["home_winrate_5"],row["elo_home_pre"]
        return row["away_gf_5"],row["away_ga_5"],row["away_winrate_5"],row["elo_away_pre"]
    hg,hga,hwr,helo=stat(h,req.home,"h"); ag,aga,awr,aelo=stat(a,req.away,"a")
    row={"elo_home_pre":helo,"elo_away_pre":aelo,"elo_diff":helo-aelo,
         "home_gf_5":hg,"home_ga_5":hga,"away_gf_5":ag,"away_ga_5":aga,
         "home_winrate_5":hwr,"away_winrate_5":awr,
         "gf_diff":hg-ag,"ga_diff":hga-aga,
         "prob_h":df["prob_h"].median(),"prob_d":df["prob_d"].median(),"prob_a":df["prob_a"].median()}
    X=pd.DataFrame([row])[FEATURES]
    xgb_p=model.predict_proba(X)[0]
    pois=poisson_pred(row)
    pois_p=np.array([pois["p_home"],pois["p_draw"],pois["p_away"]])
    market_p=np.array([row["prob_h"],row["prob_d"],row["prob_a"]])
    final=0.5*xgb_p+0.3*pois_p+0.2*market_p; final=final/final.sum()

    # 人情修正
    adj=final.copy(); note=""
    if req.soft:
        t=sum([req.soft.friendly_relation,req.soft.relegation_help,req.soft.revenge,req.soft.derby,
               req.soft.manager_conflict,req.soft.dressing_room,req.soft.star_unhappy,
               req.soft.media_distraction,req.soft.motivation,req.soft.fixture_congestion,req.soft.travel_fatigue])
        strength=np.tanh(t/3)*req.soft.source_confidence*0.06
        if abs(strength)>0.001:
            logits=np.log(np.clip(final,1e-6,1)); logits[0]+=strength*2; logits[2]-=strength*2; logits[1]-=abs(strength)*0.5
            adj=np.exp(logits-logits.max()); adj/=adj.sum(); note=req.soft.notes

    pick=int(np.argmax(final)); conf=float(final[pick]); margin=float(np.sort(final)[-1]-np.sort(final)[-2])
    rec=conf>=0.55 and margin>=0.10
    return {
        "match":{"home":req.home,"away":req.away},
        "probability":{"home":round(float(final[0]),3),"draw":round(float(final[1]),3),"away":round(float(final[2]),3)},
        "adjusted":{"home":round(float(adj[0]),3),"draw":round(float(adj[1]),3),"away":round(float(adj[2]),3)},
        "soft_note":note,
        "goals":{"lambda_home":pois["lh"],"lambda_away":pois["la"],"p_over25":round(pois["over25"],3),
                 "scores":[{"h":s[0],"a":s[1],"p":s[2]} for s in pois["scores"]]},
        "recommend":rec,"pick":["主胜","平局","客胜"][pick],"confidence":round(conf,3),"margin":round(margin,3),
    }
