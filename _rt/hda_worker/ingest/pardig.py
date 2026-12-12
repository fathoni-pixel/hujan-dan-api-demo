"""PARDIG (Google DeepMind/Research): hujan global 0,1 derajat tiap 15 menit, CC BY 4.0.

Dibaca langsung dari bucket publik Google Cloud Storage lewat HTTP anonim (tanpa GEE, tanpa akun):
- arsip NRT 2016-2025, disusun ulang per deret waktu (chunk = seluruh waktu x 5 x 5 piksel), cocok
  untuk mengambil deret panjang di wilayah kecil seperti Sumsel;
- frame langsung 2026-sekarang, satu Zarr 2D per 15 menit (latensi rata-rata ~5 jam).

Nilai asli: laju hujan sesaat (m/jam). Total bulanan = rata-rata laju (mm/jam) x jam dalam bulan.
Panduan: https://developers.google.com/weathernext/guides/pardig
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

BUCKET = "https://storage.googleapis.com/pardig_1"
TS_STORE = BUCKET + "/NRT/zarr_rechunked_as_timeseries/2016_to_2025/predictions.zarr"
LIVE_STORE = BUCKET + "/NRT/zarr/2026_to_present/{stamp}/predictions.zarr"
TS_EPOCH = datetime(2016, 1, 1, 7, 45, tzinfo=timezone.utc)   # "minutes since 2016-01-01 07:45:00"
NT = 350657
CH = 5                                                       # chunk lintang/bujur deret waktu
RES = 0.1


def lat_index(lat: float) -> int:
    """Indeks baris (lintang -90..90 selatan ke utara, 1801 nilai)."""
    return int(round((lat + 90.0) / RES))


def lon_index(lon: float) -> int:
    """Indeks kolom (bujur 0..359,9 positif ke timur)."""
    return int(round((lon % 360.0) / RES)) % 3600


@dataclass(frozen=True)
class Window:
    """Jendela piksel [i0, i1) x [j0, j1) pada grid PARDIG."""
    i0: int
    i1: int
    j0: int
    j1: int

    @classmethod
    def from_bbox(cls, west: float, south: float, east: float, north: float) -> "Window":
        return cls(lat_index(south), lat_index(north) + 1, lon_index(west), lon_index(east) + 1)

    @property
    def lats(self) -> np.ndarray:
        return -90.0 + RES * np.arange(self.i0, self.i1)

    @property
    def lons(self) -> np.ndarray:
        return RES * np.arange(self.j0, self.j1)


def _decode(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    import zstandard

    buf = zstandard.ZstdDecompressor().decompress(raw, max_output_size=int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return np.frombuffer(buf, dtype=dtype).reshape(shape)


def _get(url: str, client=None) -> bytes:
    import httpx

    from .http import USER_AGENT

    c = client or httpx.Client(timeout=120, headers={"User-Agent": USER_AGENT})
    r = c.get(url)
    r.raise_for_status()
    return r.content


def ts_times(client=None) -> np.ndarray:
    """Waktu (UTC) deret arsip sebagai datetime64[m]."""
    parts = []
    for k in range(0, (NT + 43832) // 43833):
        n = min(43833, NT - k * 43833)
        parts.append(_decode(_get(f"{TS_STORE}/time/c/{k}", client), "<i8", (43833,))[:n])
    mins = np.concatenate(parts)
    return np.datetime64("2016-01-01T07:45") + mins.astype("timedelta64[m]")


def ts_window(win: Window, client=None) -> np.ndarray:
    """Seluruh deret arsip (waktu, lintang, bujur) di jendela, dalam mm/jam."""
    out = np.full((NT, win.i1 - win.i0, win.j1 - win.j0), np.nan, dtype="float32")
    for ci in range(win.i0 // CH, (win.i1 - 1) // CH + 1):
        for cj in range(win.j0 // CH, (win.j1 - 1) // CH + 1):
            block = _decode(_get(f"{TS_STORE}/precipitation/c/0/{ci}/{cj}", client), "<f4", (NT, CH, CH))
            bi0, bj0 = ci * CH, cj * CH
            i0, i1 = max(win.i0, bi0), min(win.i1, bi0 + CH)
            j0, j1 = max(win.j0, bj0), min(win.j1, bj0 + CH)
            out[:, i0 - win.i0:i1 - win.i0, j0 - win.j0:j1 - win.j0] = block[:, i0 - bi0:i1 - bi0, j0 - bj0:j1 - bj0] * 1000.0
    return out


def live_frame(t: datetime, win: Window, client=None) -> np.ndarray | None:
    """Satu frame langsung (mm/jam) di jendela, atau None bila belum tersedia."""
    import httpx

    stamp = t.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S")
    try:
        full = _decode(_get(f"{LIVE_STORE.format(stamp=stamp)}/precipitation/c/0/0", client), "<f4", (1801, 3600))
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return None
        raise
    return full[win.i0:win.i1, win.j0:win.j1] * 1000.0


def monthly_totals_from_series(times: np.ndarray, series_mm_h: np.ndarray) -> dict[str, float]:
    """Total bulanan (mm) dari deret laju sesaat rata-rata wilayah: rata-rata laju x jam dalam bulan.

    Bulan dengan cakupan data < 90% diabaikan.
    """
    months = times.astype("datetime64[M]")
    out: dict[str, float] = {}
    for m in np.unique(months):
        sel = months == m
        vals = series_mm_h[sel]
        y, mo = int(str(m)[:4]), int(str(m)[5:7])
        expected = calendar.monthrange(y, mo)[1] * 96
        ok = np.isfinite(vals)
        if ok.sum() < 0.9 * expected:
            continue
        out[str(m)] = float(np.nanmean(vals) * 24 * calendar.monthrange(y, mo)[1])
    return out


def live_month_total(year: int, month: int, win: Window, mask: np.ndarray, step_min: int = 60,
                     client=None, workers: int = 16) -> tuple[float | None, float]:
    """Total bulanan (mm) rata-rata area mask dari frame langsung, dengan sampel tiap step_min menit.

    Kembali (total, fraksi frame tersedia). Total None bila < 90% frame tersedia.
    """
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    from .http import USER_AGENT

    days = calendar.monthrange(year, month)[1]
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    times = [start + timedelta(minutes=k) for k in range(0, days * 1440, step_min)]
    with httpx.Client(timeout=120, headers={"User-Agent": USER_AGENT}) as c:
        with ThreadPoolExecutor(workers) as ex:
            frames = list(ex.map(lambda t: live_frame(t, win, c), times))
    vals = [float(np.nanmean(f[mask])) for f in frames if f is not None]
    frac = len(vals) / len(times)
    if frac < 0.9:
        return None, frac
    return float(np.mean(vals) * 24 * days), frac


def quantile_map(x: float, src: np.ndarray, ref: np.ndarray) -> float:
    """Koreksi bias empiris: cari kuantil x di distribusi src, ambil nilai kuantil yang sama di ref."""
    src = np.sort(np.asarray(src, float))
    ref = np.sort(np.asarray(ref, float))
    q = np.interp(x, src, np.linspace(0, 1, len(src)))
    return float(np.quantile(ref, q))


def ts_area_mean(win: Window, mask: np.ndarray, client=None, workers: int = 8) -> np.ndarray:
    """Rata-rata area mask (mm/jam) per langkah waktu arsip, tanpa memuat seluruh jendela ke memori."""
    from concurrent.futures import ThreadPoolExecutor

    total = np.zeros(NT, dtype="float64")
    count = np.zeros(NT, dtype="float64")
    jobs = [(ci, cj) for ci in range(win.i0 // CH, (win.i1 - 1) // CH + 1)
            for cj in range(win.j0 // CH, (win.j1 - 1) // CH + 1)]

    def one(job):
        ci, cj = job
        bi0, bj0 = ci * CH, cj * CH
        i0, i1 = max(win.i0, bi0), min(win.i1, bi0 + CH)
        j0, j1 = max(win.j0, bj0), min(win.j1, bj0 + CH)
        m = mask[i0 - win.i0:i1 - win.i0, j0 - win.j0:j1 - win.j0]
        if not m.any():
            return None
        block = _decode(_get(f"{TS_STORE}/precipitation/c/0/{ci}/{cj}", client), "<f4", (NT, CH, CH))
        sub = block[:, i0 - bi0:i1 - bi0, j0 - bj0:j1 - bj0][:, m].astype("float64") * 1000.0
        return np.nansum(sub, axis=1), np.isfinite(sub).sum(axis=1)

    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, jobs):
            if res is not None:
                total += res[0]
                count += res[1]
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / count, np.nan)


def raster_mask(geojson: dict, win: Window) -> np.ndarray:
    """Mask piksel PARDIG yang pusatnya jatuh di poligon (mis. gambut)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    h, w = win.i1 - win.i0, win.j1 - win.j0
    # baris raster disusun utara ke selatan; grid PARDIG selatan ke utara -> balik setelah rasterisasi
    north = -90.0 + RES * (win.i1 - 1) + RES / 2
    west = RES * win.j0 - RES / 2
    tr = from_origin(west, north, RES, RES)
    geoms = [f["geometry"] for f in geojson["features"]]
    m = rasterize(geoms, out_shape=(h, w), transform=tr, fill=0, default_value=1, all_touched=False).astype(bool)
    return m[::-1]
