"""Serve the local demo and its JSON API on one origin."""
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from absa.predict_absa import load_predictor
from absa.absa_common import LABELS, fix_surrogates
from webapp.data import ASPECTS, MODEL_DIRS, experiment_results, load_catalog, read_json, recommend

LOGGER = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
Model = Literal["bert", "bert_frozen", "tfidf"]
Weight = Annotated[float, Field(strict=True, ge=0, le=5, allow_inf_nan=False)]


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Model = "bert"
    weights: dict[str, Weight]
    limit: Annotated[int, Field(strict=True, ge=1, le=10)] = 5

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, weights):
        if set(weights) != set(ASPECTS):
            raise ValueError("請為七個面向各提供一項權重。")
        if not any(weights.values()):
            raise ValueError("至少一個面向的權重需大於 0。")
        return weights


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Model = "bert"
    text: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=600)]


def checkpoint_available(model):
    directory = MODEL_DIRS[model]
    required = ("model.joblib",) if model == "tfidf" else ("model.safetensors", "config.json", "tokenizer.json")
    return all((directory / filename).is_file() for filename in required)


@asynccontextmanager
async def lifespan(app):
    app.state.catalog = load_catalog()
    app.state.experiments = experiment_results()
    app.state.predictors = {}
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Taipei Stay Lab", version="1.0.0", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/config")
def configuration(request: Request):
    return {
        "aspects": ASPECTS,
        "labels": LABELS,
        "models": [
            {"id": model, "recommendation": model in request.app.state.catalog,
             "analysis": checkpoint_available(model)}
            for model in MODEL_DIRS
        ],
    }


@app.post("/api/recommendations")
def recommendations(body: RecommendationRequest, request: Request):
    records = request.app.state.catalog.get(body.model)
    if records is None:
        raise HTTPException(503, "這個模型的房源特徵尚未建立。")
    return {"model": body.model, "candidate_count": len(records),
            "listings": recommend(records, body.weights, body.limit)}


@app.post("/api/analyze")
def analyze(body: AnalysisRequest, request: Request):
    if not checkpoint_available(body.model):
        raise HTTPException(503, "找不到這個模型的本機權重或 tokenizer。")
    state = request.app.state
    text = fix_surrogates(body.text)
    try:
        with state.inference_lock:
            if body.model not in state.predictors:
                directory = MODEL_DIRS[body.model]
                metadata = directory / "model_meta.json"
                max_length = read_json(metadata).get("max_length", 192) if metadata.is_file() else 192
                state.predictors[body.model] = load_predictor(body.model, directory, 16, max_length)
            scores = state.predictors[body.model]([(text, aspect) for aspect in ASPECTS])
        results = []
        for aspect, probabilities in zip(ASPECTS, scores, strict=True):
            label = max(LABELS, key=probabilities.__getitem__)
            results.append({"aspect": aspect, "label": label, "confidence": probabilities[label],
                            "probabilities": probabilities})
    except Exception as exc:
        LOGGER.exception("Model inference failed for %s", body.model)
        raise HTTPException(503, "模型推論失敗，請檢查服務端日誌或選擇另一個模型。") from exc
    return {"model": body.model, "aspects": results}


@app.get("/api/experiments")
def experiments(request: Request):
    return request.app.state.experiments
