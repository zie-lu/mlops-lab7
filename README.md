# Laboratorium 6. Konteneryzacja API i Docker Compose

Projekt kontynuuje Lab 5. API serwuje model `klasyfikator-nowotworow@champion` wytrenowany na zbiorze Breast Cancer Wisconsin z biblioteki scikit-learn. Zbiór jest dostępny w bibliotece. Projekt nie ma konfiguracji DVC, więc `make data` potwierdza użycie wbudowanych danych.

## Konfiguracja

`config.yaml` definiuje adres MLflow, nazwę i alias modelu, liczbę cech, domyślne parametry treningu i ustawienia Optuny. API, trening i strojenie wybierają adres w kolejności `MLFLOW_URI`, `MLFLOW_TRACKING_URI`, `config.yaml`. `OPTUNA_STORAGE` może nadpisać adres bazy Optuny.

| Usługa | Adres lub dostęp | Dane |
| --- | --- | --- |
| MLflow | `http://127.0.0.1:5001` na Macu, `http://mlflow:5000` w Compose | SQLite i artefakty w zewnętrznym wolumenie |
| FastAPI | `http://127.0.0.1:8000`, dokumentacja pod `/docs` | Ładuje model wskazany aliasem podczas startu |
| PostgreSQL 16 | `db:5432` w sieci Compose | Wolumen `postgres-data` |

Port hosta 5001 zachowuje adres MLflow stosowany w Lab 5. PostgreSQL działa na potrzeby ćwiczenia 7 i ma własny test gotowości. MLflow przechowuje metadane w SQLite.

## Uruchomienie

Polecenia wykonuj z katalogu `lab6`. Na komputerze użytym do ćwiczenia lokalny plik `.env` wybiera istniejący wolumen `lab5_mlflow-data`. Po przeniesieniu projektu ustaw `MLFLOW_VOLUME` na nazwę właściwego wolumenu w `.env`. Bez tej zmiennej Compose wybiera `mlflow-data`. Przy czystej instalacji utwórz go przez `docker volume create mlflow-data`.

Jeżeli działa wcześniejszy kontener na porcie 5001, zatrzymaj go poleceniem `docker stop mlflow-server`. Następnie uruchom MLflow i PostgreSQL, żeby w razie potrzeby móc zarejestrować model przed startem API.

```bash
docker compose up -d --wait mlflow db
```

Jeśli rejestr jest pusty, zainstaluj zależności deweloperskie i zarejestruj model.

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make train
```

Po zarejestrowaniu modelu uruchom pełny układ.

```bash
docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/model-info
python3 -c 'import json; print(json.dumps({"cechy": [1.0] * 30}))' |
  curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8000/predict
docker compose exec -T db psql -U mlflow -d mlflow -c 'SELECT version();'
docker compose exec -T api id
```

`docker compose down` usuwa kontenery i sieć projektu. Zwykłe `docker compose up -d --wait` ponownie podłącza wolumeny i przywraca dostęp do zapisanych danych. Do uruchomienia API lokalnie zatrzymaj usługę `api`, aktywuj środowisko Python i wywołaj `make serve`.

## Porównanie rozmiarów obrazów

| Wariant | Obraz | Rozmiar (B) |
| --- | --- | ---: |
| Jednoetapowy | `projekt-api:0.1` | 1 706 979 353 |
| Wieloetapowy | `projekt-api:0.2` | 1 296 932 219 |

Pomiar wykonano przez `docker image inspect` dla platformy `linux/arm64`. Wariant
wieloetapowy jest mniejszy o 410 047 134 B, czyli o 24,0%.

```bash
docker build -f Dockerfile.single -t projekt-api:0.1 .
docker compose build api
docker image inspect projekt-api:0.1 projekt-api:0.2 --format '{{index .RepoTags 0}} {{.Size}}'
```

Oba obrazy używają tej samej wersji bazowej Pythona i pliku `requirements-api.txt`. Instalacja jednoetapowa zachowuje pliki pamięci podręcznej pip w warstwie obrazu. W wariancie wieloetapowym instalacja używa `--no-cache-dir`, a etap uruchomieniowy pobiera z etapu budowania zainstalowane pakiety. Proces startuje jako użytkownik `app` o UID 10001.

## Wyniki weryfikacji

- Lokalny `make serve` zwrócił `{"status":"ok","model_zaladowany":true}`.
- W Compose `/model-info` zwrócił model w wersji 1 z trafnością testową około 95,6%. Pojedyncza predykcja i predykcja paczki zwróciły odpowiedzi HTTP 200.
- Zapytanie `SELECT version();` zwróciło PostgreSQL 16.16. Proces API działał z UID 10001.
- Przy ponownej budowie obrazu 0.1 po zmianie komentarza w `src/api.py` warstwa `RUN pip install` miała status `CACHED`.
- Oba obrazy uruchomione przez `docker run` załadowały model i zwróciły predykcję.
- Po `docker compose down` i ponownym `up` trzy usługi wróciły do stanu `healthy`. API nadal odczytywało tę samą wersję modelu, a PostgreSQL zgłosił ten sam identyfikator klastra.
- Ruff przeszedł, a pytest zaliczył 11 testów.

## Testy lokalne

```bash
source .venv/bin/activate
make lint
make test
```

Testy jednostkowe API podstawiają model i klienta rejestru. Testy modelu wykorzystują wbudowany zbiór. Oba zestawy działają bez serwera MLflow.

## Pytania pomocnicze

1. Obraz zawiera warstwy potrzebne do uruchomienia usługi i można go przenosić między środowiskami. Kontener jest instancją obrazu i dodaje do niego warstwę zapisywalną.
2. Docker może ponownie użyć warstwy instalacji zależności, gdy zmieni się wyłącznie kod lub konfiguracja.
3. `.dockerignore` ogranicza kontekst budowania. Chroni przed przypadkowym przesłaniem lokalnych środowisk, danych i plików roboczych do silnika budowania.
4. YAML przechowuje wspólne wartości domyślne, takie jak nazwa modelu. Zmienne środowiskowe pozwalają podać wartości zależne od wdrożenia, na przykład adres MLflow.
5. `yaml.safe_load` odczytuje standardowe dane YAML bez tworzenia dowolnych obiektów Pythona.
6. Nasłuch na `0.0.0.0` udostępnia usługę na interfejsie sieciowym kontenera, w tym dla innych usług i przez port publikowany na hoście.
7. Finalny obraz zawiera bazowego Pythona, zainstalowane pakiety, konfigurację i kod. Instalację przeprowadza oddzielny etap z wyłączoną pamięcią podręczną pip.
8. DNS sieci Compose rozwiązuje nazwy usług. API łączy się bezpośrednio z `mlflow:5000`.
9. Zwykłe `depends_on` ustala kolejność uruchomienia. Warunek `service_healthy` czeka na pozytywny wynik kontroli `/health` MLflow.
10. Wolumen może przeżyć usunięcie kontenera. Nowy kontener PostgreSQL dostaje dostęp do tego samego katalogu danych.
11. Usługi w sieci Compose mogą połączyć się z bazą po jej nazwie. Pominięcie `ports` ogranicza dostęp do sieci kontenerów.
