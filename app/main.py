"""Smart Crop Advisor API (FastAPI).

Vercel finds this file (app/main.py) and runs the `app` object as a serverless function.
Locally:  uvicorn app.main:app --reload   then open http://localhost:8000
"""
import json
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent  # the project folder
MODELS = ROOT / "models"

# Load the models once, when the server starts, not on every request
crop_model = joblib.load(MODELS / "crop_model.pkl")
yield_model = joblib.load(MODELS / "yield_model.pkl")
metadata = json.loads((MODELS / "metadata.json").read_text())

app = FastAPI(title="Smart Crop Advisor API")


# ---------- Request bodies: Pydantic checks types and ranges for us ----------
class SoilInput(BaseModel):
    N: float = Field(ge=0, le=300, description="Nitrogen, kg/ha")
    P: float = Field(ge=0, le=300, description="Phosphorus, kg/ha")
    K: float = Field(ge=0, le=300, description="Potassium, kg/ha")
    temperature: float = Field(ge=-10, le=60, description="°C")
    humidity: float = Field(ge=0, le=100, description="%")
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0, le=5000, description="mm")


class YieldInput(BaseModel):
    crop: str
    season: str
    state: str
    # Upper limits sit above the largest values in the training data; far bigger numbers overflow the model (500 error)
    area: float = Field(gt=0, le=1e8, description="hectares")
    rainfall: float = Field(ge=0, le=10000, description="annual rainfall, mm")
    fertilizer: float = Field(ge=0, le=1e10, description="total kg used on the area")
    pesticide: float = Field(ge=0, le=1e8, description="total kg used on the area")


# Turn Pydantic's detailed errors into one short, readable message
@app.exception_handler(RequestValidationError)
async def friendly_validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    if first["type"] == "json_invalid":
        return JSONResponse(status_code=422, content={"detail": "The request body is not valid JSON."})
    field = first["loc"][-1]
    return JSONResponse(status_code=422, content={"detail": f"{field}: {first['msg']}"})


# ---------- Endpoints ----------
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/options")
def options():
    """Dropdown values and model scores for the frontend."""
    return {
        "seasons": metadata["seasons"],
        "states": metadata["states"],
        "yield_crops": metadata["yield_crops"],
        "crop_name_map": metadata["crop_name_map"],
        "scores": metadata["scores"],
        "rows": metadata["rows"],
    }


@app.post("/api/recommend")
def recommend(data: SoilInput):
    # The model expects one row in this exact order (same as train.py)
    row = np.array([[data.N, data.P, data.K, data.temperature, data.humidity, data.ph, data.rainfall]])
    probabilities = crop_model.predict_proba(row)[0]

    # Sort crops by probability, highest first, and keep the top 3
    top_idx = np.argsort(probabilities)[::-1][:3]
    top3 = [{"crop": crop_model.classes_[i], "probability": round(float(probabilities[i]), 4)} for i in top_idx]
    best = top3[0]["crop"]

    # Link to the yield model: is this crop in the yield dataset (maybe under another name)?
    yield_crop = metadata["crop_name_map"].get(best)
    return {
        "crop": best,
        "confidence": top3[0]["probability"],
        "top3": top3,
        "yield_available": yield_crop is not None,
        "yield_crop": yield_crop,
        "usual_ranges": metadata["crop_ranges"][best],  # [low, high] per reading, middle 80% of samples
    }


@app.post("/api/yield")
def predict_yield(data: YieldInput):
    # Reject values the model never saw, with a clear message
    for value, allowed, name in [
        (data.crop, metadata["yield_crops"], "crop"),
        (data.season, metadata["seasons"], "season"),
        (data.state, metadata["states"], "state"),
    ]:
        if value not in allowed:
            raise HTTPException(status_code=400, detail=f"Unknown {name}: '{value}'. Pick one from /api/options.")

    # Same column order as train.py: Crop, Season, State, Area, Annual_Rainfall, Fertilizer, Pesticide
    # The chosen crop comes first, then every crop grown in this state and season, so one call can rank them
    crops = [data.crop, *metadata["grown"].get(data.state, {}).get(data.season, [])]
    rows = np.array([[crop, data.season, data.state, data.area, data.rainfall, data.fertilizer, data.pesticide] for crop in crops], dtype=object)
    predicted, *others = np.maximum(yield_model.predict(rows), 0.0).tolist()  # a yield can't be negative
    ranked = sorted(zip(crops[1:], others), key=lambda pair: pair[1], reverse=True)

    return {
        "crop": data.crop,
        "yield_per_hectare": round(predicted, 3),
        "total_production": round(predicted * data.area, 2),
        "unit": metadata["units"].get(data.crop, "tonnes"),  # the source counts a few crops in nuts or bales
        "top_crops": [{"crop": crop, "yield_per_hectare": round(value, 3)} for crop, value in ranked[:3]],
    }


# Serve the page and its photos when running locally. On Vercel the CDN serves public/, and the folder may not
# exist next to this function, so don't check for it at startup.
app.mount("/", StaticFiles(directory=ROOT / "public", html=True, check_dir=False))
