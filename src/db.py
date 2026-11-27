"""Store prediction history in PostgreSQL."""

import os
from contextlib import closing

import psycopg2
from psycopg2.extras import Json, RealDictCursor

SQL_UTWORZ_TABELE = """
CREATE TABLE IF NOT EXISTS predykcje (
    id SERIAL PRIMARY KEY,
    utworzono TIMESTAMPTZ NOT NULL DEFAULT now(),
    cechy JSONB NOT NULL,
    wynik INTEGER NOT NULL
)
"""


def pobierz_dsn() -> str | None:
    return os.getenv("DATABASE_URL") or None


def inicjalizuj_baze(dsn: str) -> None:
    with closing(psycopg2.connect(dsn)) as polaczenie, polaczenie:
        with polaczenie.cursor() as kursor:
            kursor.execute(SQL_UTWORZ_TABELE)


def zapisz_predykcje(dsn: str, predykcje: list[tuple[list[float], int]]) -> None:
    with closing(psycopg2.connect(dsn)) as polaczenie, polaczenie:
        with polaczenie.cursor() as kursor:
            kursor.executemany(
                "INSERT INTO predykcje (cechy, wynik) VALUES (%s, %s)",
                [(Json(cechy), wynik) for cechy, wynik in predykcje],
            )


def pobierz_historie(dsn: str, limit: int) -> list[dict]:
    with closing(psycopg2.connect(dsn)) as polaczenie, polaczenie:
        with polaczenie.cursor(cursor_factory=RealDictCursor) as kursor:
            kursor.execute(
                "SELECT id, utworzono, cechy, wynik "
                "FROM predykcje ORDER BY id DESC LIMIT %s",
                (limit,),
            )
            return kursor.fetchall()
