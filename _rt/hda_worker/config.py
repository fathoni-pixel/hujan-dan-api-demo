"""Konfigurasi dari variabel lingkungan (lihat .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Kotak batas Provinsi Sumatera Selatan (lon barat, lat selatan, lon timur, lat utara), WGS84.
SUMSEL_BBOX: tuple[float, float, float, float] = (102.0, -5.0, 106.5, -1.5)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    firms_map_key: str = field(default_factory=lambda: os.getenv("FIRMS_MAP_KEY", ""))
    bmkg_adm4_codes: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            c.strip() for c in os.getenv("BMKG_ADM4_CODES", "").split(",") if c.strip()
        )
    )
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("HDA_DATA_DIR", "./data")))

    @property
    def psycopg_url(self) -> str:
        # SQLAlchemy memakai awalan postgresql+psycopg://, psycopg langsung memakai postgresql://
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")


def settings() -> Settings:
    return Settings()
