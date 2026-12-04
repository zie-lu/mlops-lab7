"""Informacja o wersji usługi predykcyjnej."""

import os

WERSJA_API = "1.0.0"


def pobierz_wersje() -> str:
    """Zwraca numer wersji usługi."""
    return WERSJA_API
