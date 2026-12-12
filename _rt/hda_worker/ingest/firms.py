"""Titik api NASA FIRMS lewat Area API (CSV). Butuh MAP_KEY gratis."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime, timezone

from ..config import SUMSEL_BBOX

AREA_API = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{bbox}/{days}"

# id sumber di database -> nama sumber FIRMS
SOURCES = {
    "firms_viirs_snpp": "VIIRS_SNPP_NRT",
    "firms_viirs_noaa20": "VIIRS_NOAA20_NRT",
    "firms_modis": "MODIS_NRT",
}


@dataclass(frozen=True)
class Hotspot:
    lat: float
    lon: float
    acq_time: datetime
    confidence: str
    frp: float | None
    daynight: str


def area_url(map_key: str, source: str, bbox=SUMSEL_BBOX, days: int = 1) -> str:
    if not 1 <= days <= 10:
        raise ValueError("FIRMS Area API menerima 1 sampai 10 hari")
    w, s, e, n = bbox
    return AREA_API.format(key=map_key, source=source, bbox=f"{w},{s},{e},{n}", days=days)


def parse_csv(text: str, drop_low_confidence: bool = True) -> list[Hotspot]:
    """Baca CSV FIRMS (VIIRS atau MODIS). Confidence rendah dibuang, sesuai metode paper gambut.

    VIIRS memakai confidence l/n/h; MODIS memakai angka 0-100 (di bawah 30 dianggap rendah).
    """
    out: list[Hotspot] = []
    for row in csv.DictReader(io.StringIO(text)):
        conf = (row.get("confidence") or "").strip()
        if drop_low_confidence and _is_low(conf):
            continue
        hhmm = row["acq_time"].strip().zfill(4)
        t = datetime.strptime(f"{row['acq_date'].strip()} {hhmm}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
        frp = row.get("frp")
        out.append(
            Hotspot(
                lat=float(row["latitude"]),
                lon=float(row["longitude"]),
                acq_time=t,
                confidence=conf,
                frp=float(frp) if frp not in (None, "") else None,
                daynight=(row.get("daynight") or "").strip()[:1],
            )
        )
    return out


def _is_low(conf: str) -> bool:
    if conf.lower() in ("l", "low"):
        return True
    if conf.isdigit():
        return int(conf) < 30
    return False


def fetch_area(map_key: str, source_id: str, days: int = 1) -> tuple[str, bytes, list[Hotspot]]:
    from .http import get_bytes

    if not map_key:
        raise RuntimeError("FIRMS_MAP_KEY kosong. Daftar di https://firms.modaps.eosdis.nasa.gov/api/map_key/")
    url = area_url(map_key, SOURCES[source_id], days=days)
    payload = get_bytes(url)
    text = payload.decode("utf-8", errors="replace")
    if not text.startswith("latitude"):
        raise RuntimeError(f"Respons FIRMS tidak terduga: {text[:200]}")
    return url, payload, parse_csv(text)
