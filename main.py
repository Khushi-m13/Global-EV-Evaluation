from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

app = FastAPI()
templates = Jinja2Templates(directory="templets")

# Load models
kmeans = joblib.load("ev_cluster_model.pkl")
scaler = joblib.load("ev_scaler.pkl")
cluster_labels = joblib.load("ev_cluster_labels.pkl")

# Load dataset
df = pd.read_csv("IEA Global EV Data 2024.csv")

df = df[df["parameter"] == "EV sales"]
df = df[~df["region"].isin([
    "World",
    "EU27",
    "Europe",
    "Rest of the world"
])]

ts_df = df.pivot_table(
    index="year",
    columns="region",
    values="value"
).fillna(0).astype(float)

current_year = 2026


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, country: str = Form(...)):

    if country not in ts_df.columns:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "Country not found."
        })

    d = ts_df[[country]].replace(0, np.nan).dropna()

    if len(d) < 3:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "Not enough historical data."
        })

    latest_sales = d.iloc[-1][country]

    cagr = (latest_sales / d.iloc[0][country]) ** (1 / (len(d)-1)) - 1

    X = (d.index - d.index.min()).values.reshape(-1, 1)
    y = np.log1p(d[country].values)

    model = LinearRegression().fit(X, y)
    future_X = np.array([[current_year - d.index.min()]])
    predicted_2026 = np.expm1(model.predict(future_X)[0])

    input_data = [[
        np.log1p(latest_sales),
        np.log1p(predicted_2026),
        cagr
    ]]

    scaled = scaler.transform(input_data)
    cluster = kmeans.predict(scaled)[0]
    status = cluster_labels[cluster]

    return templates.TemplateResponse("index.html", {
        "request": request,
        "country": country,
        "latest": int(latest_sales),
        "predicted": int(predicted_2026),
        "cagr": round(float(cagr)*100, 2),
        "status": status
    })
