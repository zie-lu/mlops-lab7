"""Export the model selected by the registry alias for an offline deployment."""

import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from src.config import CONFIG, tracking_uri

KATALOG_DOCELOWY = Path("artefakty/model")


def main() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    klient = mlflow.tracking.MlflowClient()
    nazwa = CONFIG["model"]["nazwa"]
    alias = CONFIG["model"]["alias"]
    wersja = klient.get_model_version_by_alias(nazwa, alias)
    identyfikator = f"models:/{nazwa}/{wersja.version}"
    metryki = klient.get_run(wersja.run_id).data.metrics if wersja.run_id else {}
    print(f"Pobieranie modelu: {identyfikator} (alias: {alias})")

    katalog_artefaktow = KATALOG_DOCELOWY.parent
    katalog_artefaktow.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".eksport-", dir=katalog_artefaktow) as katalog:
        pobrany_model = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=identyfikator, dst_path=katalog
            )
        )
        if not (pobrany_model / "MLmodel").is_file():
            raise RuntimeError(
                f"Brak pliku MLmodel w pobranym artefakcie: {pobrany_model}"
            )

        metadane = {
            "nazwa_modelu": wersja.name,
            "wersja": wersja.version,
            "metryki": metryki,
        }
        (pobrany_model / "model-info.json").write_text(
            json.dumps(metadane, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        with (katalog_artefaktow / ".export.lock").open("a") as blokada:
            fcntl.flock(blokada, fcntl.LOCK_EX)
            poprzedni_model = Path(katalog) / "poprzedni-model"
            if KATALOG_DOCELOWY.exists():
                KATALOG_DOCELOWY.rename(poprzedni_model)
            try:
                pobrany_model.rename(KATALOG_DOCELOWY)
            except OSError:
                if poprzedni_model.exists():
                    poprzedni_model.rename(KATALOG_DOCELOWY)
                raise

    print(f"Model zapisano w katalogu: {KATALOG_DOCELOWY.resolve()}")


if __name__ == "__main__":
    main()
