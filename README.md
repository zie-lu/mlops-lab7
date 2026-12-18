# Samowystarczalny obraz API i historia predykcji

FastAPI zapisuje każdą udaną predykcję w PostgreSQL. MLflow zapisuje metadane eksperymentów i rejestru modeli w osobnej bazie na tym samym serwerze PostgreSQL. Pliki modeli pozostają w nazwanym wolumenie MLflow.

| Usługa | Dostęp |
| --- | --- |
| FastAPI | `http://127.0.0.1:8001/docs` |
| MLflow | `http://127.0.0.1:5002` |
| PostgreSQL 16 | `db:5432` w sieci Compose |

Porty hosta pozwalają uruchamiać Lab 6 równolegle. W Lab 7 baza `mlflow` zawiera tabelę `predykcje`, a baza `mlflow_metadata` przechowuje metadane MLflow. Skrypt w `postgres/01-mlflow.sql` tworzy drugą bazę przy pierwszym uruchomieniu pustego wolumenu Lab 7. Zarejestrowanie modelu w tym projekcie tworzy wpis w nowym rejestrze MLflow.

## Konfiguracja i uruchomienie

Przy przenoszeniu projektu skopiuj `.env.example` do `.env`, ustaw `POSTGRES_PASSWORD` i ogranicz uprawnienia pliku poleceniem `chmod 600 .env`. Na stanowisku laboratoryjnym plik jest już skonfigurowany i wskazuje przez `MLFLOW_VOLUME` na istniejący wolumen `lab5_mlflow-data`. W nowym środowisku można pozostawić `MLFLOW_VOLUME` puste i utworzyć domyślny wolumen poleceniem `docker volume create mlflow-data`.

Aplikacje otrzymują adresy baz i hasło przez środowisko. Sterownik PostgreSQL pobiera hasło z `PGPASSWORD`, co pozwala użyć specjalnych znaków w haśle bez kodowania go w adresie. Plik `.env` jest wykluczony z Git i kontekstu budowania obrazu.

```bash
docker compose config --quiet
docker compose up -d --build --wait db mlflow
```

Jeżeli rejestr MLflow jest pusty, utwórz środowisko i zarejestruj model.

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make train
```

Wyeksportuj model wskazywany przez alias `champion` i uruchom API. Compose
uruchomi bazę potrzebną do zapisu historii.

```bash
make export-model
docker compose up -d --build --wait api
docker compose ps
```

## Sprawdzenie obrazu bez serwera MLflow

Cel `make export-model` zapisuje model, jego numer wersji i metryki w
`artefakty/model`. Adres serwera można zmienić przez `MLFLOW_URI`. Obraz
domyślnie odczytuje ten katalog, a `SCIEZKA_MODELU` pozwala wskazać inny.
Do pracy z rejestrem użyj `ZRODLO_MODELU=rejestr make serve`.

```bash
make export-model
docker build -t projekt-api:cloud .
docker compose down
docker run --rm -p 8000:8000 projekt-api:cloud
```

W drugim terminalu sprawdź stan i metadane modelu.

```bash
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/model-info
```

## Predykcje i historia

```bash
for n in 1 2 3; do
  python3 -c 'import json, sys; print(json.dumps({"cechy": [float(sys.argv[1])] * 30}))' "$n" |
    curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8001/predict
done
curl -fsS 'http://127.0.0.1:8001/history?limit=5'
docker compose exec -T db psql -U mlflow -d mlflow -c '\\d predykcje'
docker compose exec -T db psql -U mlflow -d mlflow_metadata -c '\\dt'
```

`/predict-batch` zapisuje wszystkie pozycje paczki w jednej transakcji. Historia zwraca rekordy od najnowszego. Każdy rekord zawiera identyfikator, czas zapisu, pełny wektor cech w JSONB i przewidzianą klasę. Domyślnie zwraca 10 rekordów, a parametr `limit` przyjmuje wartości od 1 do 100. Lokalnie `make serve` może wykonywać predykcje bez `DATABASE_URL`. W tym trybie `/history` zwraca HTTP 503.

```bash
docker compose down
docker compose up -d --wait
curl -fsS 'http://127.0.0.1:8001/history?limit=5'
```

Zwykłe `down` zachowuje wolumeny. Zmienne inicjalizacji obrazu PostgreSQL działają tylko dla pustego katalogu danych. Zmiana hasła istniejącej roli wymaga aktualizacji w PostgreSQL i w `.env`.

## Publikacja obrazu w Docker Hub

Po scaleniu do `main` przygotuj paczkę z tym samym modelem, którego użyto
do sprawdzenia obrazu. Dołącz ją do wydania GitHub z tagiem `v1.1.0`.

```bash
tar -czf artefakty/model.tar.gz artefakty/model
gh release create v1.1.0 artefakty/model.tar.gz --verify-tag --generate-notes
```

Po opublikowaniu wydania GitHub Actions pobierze model z załącznika, zbuduje
i przeskanuje obraz, a następnie opublikuje go w Docker Hub z tagami
`v1.1.0` i `1.1.0`. Repozytorium docelowe ustawia `DOCKERHUB_USERNAME`,
a użycie opublikowanego obrazu można wymusić przez `API_IMAGE_REPOSITORY`
i `API_IMAGE_TAG` w Compose.

## Weryfikacja

- API zapisało trzy pojedyncze predykcje i dwie pozycje z jednej paczki. PostgreSQL potwierdził pięć rekordów z danymi wejściowymi typu `jsonb`.
- Po odtworzeniu kontenerów `/history?limit=5` zwrócił te same rekordy, a MLflow zwrócił ten sam przebieg `trening-finalny`. Zapytanie `\dt` potwierdziło obecność tabel MLflow, m.in. `experiments`, `runs` i `registered_model_aliases`.
- Rejestr Lab 7 zawiera model `klasyfikator-nowotworow` w wersji 1 z aliasem `champion`. Zarejestrowana trafność testowa to 95,6%.
- Ruff i wszystkie 15 testów pytest przeszły.

## Pytania pomocnicze

1. Rejestr udostępnia obrazy środowiskom uruchomieniowym i przechowuje ich warstwy oraz manifesty. Repozytorium Git przechowuje kod i konfigurację potrzebne do zbudowania obrazu.
2. `docker tag` przypisuje dodatkową nazwę temu samemu obrazowi. Publikacja obu znaczników może ponownie wykorzystać warstwy przesłane za pierwszym razem.
3. `latest` może zmienić zawartość po kolejnej publikacji. Znacznik wersji ułatwia odtworzenie wdrożenia, a digest wskazuje konkretny manifest.
4. Token pozwala ograniczyć uprawnienia klienta i wycofać dostęp niezależnie od hasła konta.
5. `.env.example` dokumentuje zmienne potrzebne do uruchomienia projektu i jest bezpieczny do wersjonowania. Wartości lokalne trafiają do ignorowanego pliku `.env`.
6. Obraz PostgreSQL odczytuje zmienne inicjalizacyjne podczas tworzenia klastra danych. Istniejące role i hasła odczytuje z wolumenu.
7. `docker compose down` usuwa kontenery i sieć. `down -v` usuwa również wolumeny zarządzane przez Compose. Wolumen `mlflow-data` jest zewnętrzny.
8. Wbudowany DNS sieci Compose rozwiązuje nazwę usługi `db` na adres kontenera.
9. JSONB pozwala przechować wektor cech jako jedną wartość, także kiedy modele wykorzystują różną liczbę cech.
10. Opcjonalny `DATABASE_URL` pozwala uruchomić predykcje lokalnie. Bez bazy `/history` zwraca HTTP 503.
