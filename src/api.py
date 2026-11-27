from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

import mlflow
import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, FiniteFloat

from src import db
from src.config import CONFIG, tracking_uri

MLFLOW_URI = tracking_uri()
NAZWA_MODELU = CONFIG["model"]["nazwa"]
ALIAS_MODELU = CONFIG["model"]["alias"]
LICZBA_CECH = CONFIG["model"]["liczba_cech"]


class ZadaniePredykcji(BaseModel):
    cechy: list[FiniteFloat] = Field(
        ...,
        min_length=LICZBA_CECH,
        max_length=LICZBA_CECH,
        description="Wektor cech pojedynczej obserwacji",
    )


class OdpowiedzPredykcji(BaseModel):
    klasa: int = Field(description="Przewidziana etykieta klasy")
    prawdopodobienstwo: float = Field(
        ge=0.0,
        le=1.0,
        description="Prawdopodobienstwo przewidzianej klasy",
    )


class ZadaniePredykcjiPaczki(BaseModel):
    obserwacje: list[ZadaniePredykcji] = Field(
        min_length=1,
        description=f"Obserwacje do predykcji, każda zawiera wektor {LICZBA_CECH} cech",
    )


class OdpowiedzPredykcjiPaczki(BaseModel):
    predykcje: list[OdpowiedzPredykcji]


class InformacjeModelu(BaseModel):
    nazwa_modelu: str = Field(description="Nazwa modelu w rejestrze MLflow")
    wersja: str = Field(description="Wersja wskazywana przez alias")
    metryki: dict[str, float] = Field(
        description="Metryki zapisane w uruchomieniu treningowym"
    )


class RekordPredykcji(BaseModel):
    id: int
    utworzono: datetime
    cechy: list[float]
    wynik: int


class HistoriaPredykcji(BaseModel):
    rekordy: list[RekordPredykcji]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and prepare prediction history before serving requests."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    model = mlflow.sklearn.load_model(f"models:/{NAZWA_MODELU}@{ALIAS_MODELU}")
    dsn = db.pobierz_dsn()
    if dsn:
        db.inicjalizuj_baze(dsn)
    app.state.model = model
    app.state.db_dsn = dsn
    try:
        yield
    finally:
        app.state.model = None
        app.state.db_dsn = None


app = FastAPI(
    title="API projektu semestralnego",
    description="Serwowanie modelu klasyfikacyjnego z rejestru MLflow",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    model_zaladowany = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_zaladowany": model_zaladowany}


@app.get("/model-info", response_model=InformacjeModelu)
def model_info():
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.tracking.MlflowClient()
    wersja_modelu = client.get_model_version_by_alias(NAZWA_MODELU, ALIAS_MODELU)
    uruchomienie = client.get_run(wersja_modelu.run_id)
    return InformacjeModelu(
        nazwa_modelu=wersja_modelu.name,
        wersja=wersja_modelu.version,
        metryki=uruchomienie.data.metrics,
    )


@app.get("/history", response_model=HistoriaPredykcji)
def historia(limit: Annotated[int, Query(ge=1, le=100)] = 10):
    """Return the newest persisted predictions."""
    dsn = getattr(app.state, "db_dsn", None)
    if not dsn:
        raise HTTPException(
            status_code=503, detail="Baza danych nie jest skonfigurowana"
        )
    return {"rekordy": db.pobierz_historie(dsn, limit)}


@app.post("/predict", response_model=OdpowiedzPredykcji)
def predict(zadanie: ZadaniePredykcji):
    obserwacja = np.array(zadanie.cechy).reshape(1, -1)
    klasa = int(app.state.model.predict(obserwacja)[0])
    prawdopodobienstwa = app.state.model.predict_proba(obserwacja)[0]
    dsn = getattr(app.state, "db_dsn", None)
    if dsn:
        db.zapisz_predykcje(dsn, [(zadanie.cechy, klasa)])
    return OdpowiedzPredykcji(
        klasa=klasa,
        prawdopodobienstwo=float(prawdopodobienstwa[klasa]),
    )


@app.post("/predict-batch", response_model=OdpowiedzPredykcjiPaczki)
def predict_batch(zadanie: ZadaniePredykcjiPaczki):
    obserwacje = np.array([obserwacja.cechy for obserwacja in zadanie.obserwacje])
    klasy = app.state.model.predict(obserwacje)
    prawdopodobienstwa = app.state.model.predict_proba(obserwacje)
    predykcje = [
        OdpowiedzPredykcji(
            klasa=int(klasa),
            prawdopodobienstwo=float(prawdopodobienstwa[i][int(klasa)]),
        )
        for i, klasa in enumerate(klasy)
    ]
    dsn = getattr(app.state, "db_dsn", None)
    if dsn:
        db.zapisz_predykcje(
            dsn,
            [
                (obserwacja.cechy, predykcja.klasa)
                for obserwacja, predykcja in zip(
                    zadanie.obserwacje, predykcje, strict=True
                )
            ],
        )
    return OdpowiedzPredykcjiPaczki(predykcje=predykcje)
