from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import CONFIG, tracking_uri

MLFLOW_URI = tracking_uri()
NAZWA_MODELU = CONFIG["model"]["nazwa"]
ALIAS_MODELU = CONFIG["model"]["alias"]
LICZBA_CECH = CONFIG["model"]["liczba_cech"]


class ZadaniePredykcji(BaseModel):
    cechy: list[float] = Field(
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the registered model at startup and clear it at shutdown."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    app.state.model = mlflow.sklearn.load_model(
        f"models:/{NAZWA_MODELU}@{ALIAS_MODELU}"
    )
    yield
    app.state.model = None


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


@app.post("/predict", response_model=OdpowiedzPredykcji)
def predict(zadanie: ZadaniePredykcji):
    obserwacja = np.array(zadanie.cechy).reshape(1, -1)
    klasa = int(app.state.model.predict(obserwacja)[0])
    prawdopodobienstwa = app.state.model.predict_proba(obserwacja)[0]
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
    return OdpowiedzPredykcjiPaczki(predykcje=predykcje)
