"""API tests use a stub model and do not connect to MLflow."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import api


class ModelZastepczy:
    """Small deterministic substitute for the registered classifier."""

    def __init__(self):
        self.predict_wywolania = 0
        self.predict_proba_wywolania = 0
        self.ksztalt_wejscia = None

    def predict(self, obserwacja):
        self.predict_wywolania += 1
        self.ksztalt_wejscia = obserwacja.shape
        return [1] * len(obserwacja)

    def predict_proba(self, obserwacja):
        self.predict_proba_wywolania += 1
        return [[0.2, 0.8] for _ in obserwacja]


@pytest.fixture
def klient(monkeypatch):
    # TestClient(app) without a context manager skips lifespan; the model is
    # supplied directly so tests remain independent of the MLflow service.
    monkeypatch.setattr(api.app.state, "model", ModelZastepczy(), raising=False)
    return TestClient(api.app)


def test_health(klient):
    odpowiedz = klient.get("/health")

    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"status": "ok", "model_zaladowany": True}


def test_uruchomienie_z_lokalnym_modelem(tmp_path, monkeypatch):
    metadane = {
        "nazwa_modelu": api.NAZWA_MODELU,
        "wersja": "7",
        "metryki": {"accuracy": 0.95},
    }
    (tmp_path / "model-info.json").write_text(json.dumps(metadane), encoding="utf-8")

    def brak_rejestru(*args, **kwargs):
        pytest.fail("Tryb lokalny wymaga dostępu wyłącznie do plików modelu")

    def zaladuj_model(sciezka):
        assert sciezka == str(tmp_path.resolve())
        return ModelZastepczy()

    monkeypatch.setattr(api, "ZRODLO_MODELU", "lokalne")
    monkeypatch.setattr(api, "SCIEZKA_MODELU", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(api.mlflow, "set_tracking_uri", brak_rejestru)
    monkeypatch.setattr(api.mlflow.tracking, "MlflowClient", brak_rejestru)
    monkeypatch.setattr(api.mlflow.sklearn, "load_model", zaladuj_model)

    with TestClient(api.app) as klient:
        assert klient.get("/health").json()["model_zaladowany"] is True
        assert klient.get("/model-info").json() == metadane


def test_poprawna_predykcja(klient):
    odpowiedz = klient.post("/predict", json={"cechy": [1.0] * api.LICZBA_CECH})

    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"klasa": 1, "prawdopodobienstwo": 0.8}


def test_nieprawidlowa_liczba_cech(klient):
    odpowiedz = klient.post("/predict", json={"cechy": [1.0, 2.0, 3.0]})

    assert odpowiedz.status_code == 422


def test_predykcja_paczki_jednym_wywolaniem(klient):
    cechy = [1.0] * api.LICZBA_CECH
    odpowiedz = klient.post(
        "/predict-batch",
        json={"obserwacje": [{"cechy": cechy}, {"cechy": cechy}]},
    )

    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {
        "predykcje": [
            {"klasa": 1, "prawdopodobienstwo": 0.8},
            {"klasa": 1, "prawdopodobienstwo": 0.8},
        ]
    }
    model = klient.app.state.model
    assert model.predict_wywolania == 1
    assert model.predict_proba_wywolania == 1
    assert model.ksztalt_wejscia == (2, api.LICZBA_CECH)


def test_model_info_pobiera_dane_z_mlflow(klient, monkeypatch):
    monkeypatch.setattr(api, "ZRODLO_MODELU", "rejestr")

    class KlientMlflowZastepczy:
        def get_model_version_by_alias(self, nazwa, alias):
            assert (nazwa, alias) == (api.NAZWA_MODELU, api.ALIAS_MODELU)
            return SimpleNamespace(name=nazwa, version="7", run_id="run-123")

        def get_run(self, run_id):
            assert run_id == "run-123"
            return SimpleNamespace(data=SimpleNamespace(metrics={"accuracy": 0.95}))

    monkeypatch.setattr(api.mlflow.tracking, "MlflowClient", KlientMlflowZastepczy)
    odpowiedz = klient.get("/model-info")

    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {
        "nazwa_modelu": api.NAZWA_MODELU,
        "wersja": "7",
        "metryki": {"accuracy": 0.95},
    }


def test_historia_bez_bazy(klient, monkeypatch):
    monkeypatch.setattr(api.app.state, "db_dsn", None, raising=False)

    odpowiedz = klient.get("/history")

    assert odpowiedz.status_code == 503


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_historia_odrzuca_nieprawidlowy_limit(klient, limit):
    odpowiedz = klient.get("/history", params={"limit": limit})

    assert odpowiedz.status_code == 422
