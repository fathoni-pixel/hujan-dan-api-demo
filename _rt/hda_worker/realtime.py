"""Produk waktu nyata: awan Himawari-9, perkiraan hujan, titik panas 24 jam, hujan PARDIG 24 jam.

    hda waktu-nyata            (atau python -m hda_worker.realtime)

Keluaran di folder produk (sama dengan `hda products`), semua berawalan rt_:
  rt_himawari.json        bingkai terakhir (waktu, gambar, batas) + status hujan per kab/kota dan per DAS
  rt_him_<n>.png          gambar suhu puncak awan (kanal 13, 10,4 um), n = 0 terlama .. N-1 terbaru
  rt_hotspots.geojson     titik panas VIIRS 24 jam terakhir (S-NPP, NOAA-20, NOAA-21), keyakinan rendah dibuang
  rt_pardig.json          hujan 24 jam PARDIG per kab/kota dan DAS (latensi PARDIG ~5 jam) + rt_pardig.png

Sumber:
- Himawari-9 AHI, ubin ISatSS NOAA di bucket publik AWS noaa-himawari9 (tiap 10 menit, ubin T046 memuat Sumsel).
  Data JMA, didistribusikan NOAA.
- Laju hujan dari suhu awan memakai Auto-Estimator (Vicente dkk. 1998): R = 1,1183e11 exp(-3,6382e-2 T^1,2) mm/jam.
  Ini perkiraan kasar dari awan dingin, bukan pengukuran; cenderung melebih-lebihkan luas hujan di bawah awan sirus.
- NASA FIRMS, berkas CSV 24 jam Asia Tenggara (tanpa kunci); bila FIRMS_MAP_KEY ada, Area API dipakai.
- PARDIG (Google), frame langsung 15 menit, CC BY 4.0.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .config import SUMSEL_BBOX

_REPO = Path(__file__).resolve().parents[2]
# batas kab/kota dan DAS (data/base); di repo demo publik diarahkan lewat HDA_REPO_DATA
DATA = Path(os.environ.get("HDA_REPO_DATA") or _REPO / "data")

HIM_BUCKET = "https://noaa-himawari9.s3.amazonaws.com"
HIM_PREFIX = "AHI-L2-FLDK-ISatSS"
HIM_TILE = "OR_HFD-020-B12-M1C13-T046"      # kanal 13, 2 km, ubin baris 2750-3299 kolom 550-1099
SAT_LON, SAT_H = 140.7, 35785831.0
GRID = 0.02                                 # derajat, ~2 km seperti resolusi asli
N_FRAMES = 6                                # 1 jam terakhir

FIRMS_24H = [
    ("VIIRS S-NPP", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_SouthEast_Asia_24h.csv"),
    ("VIIRS NOAA-20", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_SouthEast_Asia_24h.csv"),
    ("VIIRS NOAA-21", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_SouthEast_Asia_24h.csv"),
]

# kelas intensitas hujan per jam (BMKG): ringan 1-5, sedang 5-10, lebat 10-20, sangat lebat > 20 mm/jam
KELAS = [(20.0, "sangat_lebat"), (10.0, "lebat"), (5.0, "sedang"), (1.0, "ringan")]
LABEL = {"sangat_lebat": "Sangat lebat", "lebat": "Lebat", "sedang": "Sedang", "ringan": "Ringan", "lokal": "Hujan lokal", "tidak_hujan": "Tidak hujan"}
# rentang intensitas tiap kelas (mm/jam) dan suhu puncak awan setara menurut Auto-Estimator
RENTANG = {"tidak_hujan": {"mm_jam": "< 1", "bt": "> 235 K (> -38 degC)"},
           "lokal": {"mm_jam": ">= 1 di 1-5 % luas", "bt": "< 235 K setempat"},
           "ringan": {"mm_jam": "1-5", "bt": "222-235 K (-51 s.d. -38 degC)"},
           "sedang": {"mm_jam": "5-10", "bt": "217-222 K (-56 s.d. -51 degC)"},
           "lebat": {"mm_jam": "10-20", "bt": "211-217 K (-62 s.d. -56 degC)"},
           "sangat_lebat": {"mm_jam": "> 20", "bt": "< 211 K (< -62 degC)"}}
AREA_MIN = 0.05     # kelas wilayah = kelas tertinggi yang menutupi >= 5 % luas wilayah

_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


# ---------------------------------------------------------------- grid & wilayah

def grid(bbox=SUMSEL_BBOX, res=GRID):
    w, s, e, n = bbox
    lons = np.arange(w + res / 2, e, res)
    lats = np.arange(n - res / 2, s, -res)          # utara ke selatan (baris gambar)
    return lons, lats


def region_masks(lons, lats, res=GRID) -> dict[str, dict]:
    """Mask piksel per kab/kota, kecamatan dan DAS utama: {"kab": {kode: (nama, mask)}, "kec": {...}, "das": {...}}.

    all_touched: kecamatan kecil (kota) tetap mendapat piksel, dan kecamatan yang tersentuh awan ikut naik statusnya.
    """
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    tr = from_origin(lons[0] - res / 2, lats[0] + res / 2, res, res)
    shape = (len(lats), len(lons))
    out = {"kab": {}, "kec": {}, "das": {}}
    srcs = [("kab", DATA / "base" / "sumsel_kabkota.geojson", "kode", "nama"),
            ("kec", DATA / "base" / "sumsel_kecamatan_web.geojson", "kode", "nama"),
            ("das", DATA / "base" / "das_utama_sumsel_web.geojson", "kode", "nama")]
    for grp, p, kk, nk in srcs:
        if not p.exists():
            continue
        for f in json.loads(p.read_text(encoding="utf-8"))["features"]:
            if grp == "das" and (f["properties"].get("porsi_sumsel") or 0) < 0.1:
                continue
            m = rasterize([f["geometry"]], out_shape=shape, transform=tr, fill=0, default_value=1, all_touched=True).astype(bool)
            if m.any():
                out[grp][str(f["properties"][kk])] = (f["properties"][nk], m)
    return out


# ---------------------------------------------------------------- Himawari

def _s3_keys(prefix: str, client) -> list[str]:
    r = client.get(f"{HIM_BUCKET}/?list-type=2&prefix={prefix}")
    r.raise_for_status()
    root = ET.fromstring(r.text)
    return [el.text for el in root.findall(".//s3:Contents/s3:Key", _NS) if el.text]


def him_slots(now: datetime, n: int, client, back: int = 12) -> list[tuple[datetime, str]]:
    """n slot 10 menit terbaru yang ubinnya sudah terbit (terbaru terakhir)."""
    t = now.astimezone(timezone.utc).replace(second=0, microsecond=0)
    t = t.replace(minute=t.minute - t.minute % 10)
    found = []
    for k in range(back):
        s = t - timedelta(minutes=10 * k)
        keys = _s3_keys(f"{HIM_PREFIX}/{s:%Y/%m/%d/%H%M}/{HIM_TILE}", client)
        if keys:
            found.append((s, keys[0]))
            if len(found) == n:
                break
    return found[::-1]


def read_tile(raw: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ubin ISatSS -> (x microrad, y microrad, suhu kecerahan K)."""
    import h5py

    def unpack(d):
        v = d[...].astype("float64")
        bad = v < 0 if d.dtype.kind == "i" and d.name.endswith("CMI") else np.zeros(v.shape, bool)
        v = v * float(np.ravel(d.attrs.get("scale_factor", [1.0]))[0]) + float(np.ravel(d.attrs.get("add_offset", [0.0]))[0])
        v[bad] = np.nan
        return v

    with h5py.File(io.BytesIO(raw), "r") as f:
        return unpack(f["x"]), unpack(f["y"]), unpack(f["Sectorized_CMI"])


def regrid(x, y, bt, lons, lats) -> np.ndarray:
    """Tetangga terdekat dari grid geostasioner (sapuan y, seperti Himawari) ke grid lon/lat."""
    from pyproj import Proj
    p = Proj(proj="geos", h=SAT_H, lon_0=SAT_LON, sweep="y", a=6378137.0, b=6356752.31414)
    lo, la = np.meshgrid(lons, lats)
    px, py = p(lo, la)
    gx, gy = px / SAT_H * 1e6, py / SAT_H * 1e6
    j = np.rint((gx - x[0]) / (x[1] - x[0])).astype(int)
    i = np.rint((gy - y[0]) / (y[1] - y[0])).astype(int)
    ok = (i >= 0) & (i < len(y)) & (j >= 0) & (j < len(x))
    out = np.full(lo.shape, np.nan)
    out[ok] = bt[i[ok], j[ok]]
    return out



# ---------------------------------------------------------------- koreksi paralaks
# Mengikuti metode paper KILAT (Fathoni dkk.): piksel lebih dingin dari -20 degC dipindah ke posisi
# sebenarnya di bawah puncak awan. Tinggi puncak awan (CTH) dari laju susut tetap 6,0 K/km mulai
# 295,8 K pada 0,8 km, dibatasi 16,5 km (paper memakai profil ERA5 bila ada; waktu nyata belum).
# Garis pandang dari satelit (140,7 BT, jari-jari geosentris 42.164 km) dipotong dengan elipsoid
# WGS84 yang dinaikkan setinggi CTH. Piksel yang dipindah diletakkan dengan jejaknya, nilai
# terdingin dipertahankan; lubang dengan >= 5 dari 8 tetangga valid diisi median tetangga, celah
# yang lebih besar dianggap bebas awan. Piksel lebih hangat dari -20 degC tidak dipindah.
PLX_BT = 253.15             # -20 degC
PLX_LAPSE, PLX_T0, PLX_Z0, PLX_ZMAX = 6.0, 295.8, 0.8, 16.5
SAT_R = 42164.0e3
WGS_A, WGS_B = 6378137.0, 6356752.314245
BEBAS_AWAN_K = 295.0        # nilai pengisi untuk celah bebas awan


def cloud_top_km(bt: np.ndarray) -> np.ndarray:
    return np.clip(PLX_Z0 + (PLX_T0 - bt) / PLX_LAPSE, PLX_Z0, PLX_ZMAX)


def parallax_shift(lon, lat, h_km, sat_lon=SAT_LON):
    """Posisi tampak (lon, lat permukaan) -> posisi sebenarnya awan setinggi h_km (lon, lat)."""
    from pyproj import Transformer
    lon, lat, h = (np.asarray(v, float) for v in (lon, lat, h_km))
    to_xyz = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    to_lla = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    px, py, pz = to_xyz.transform(lon, lat, np.zeros_like(lon))
    sl = np.radians(sat_lon)
    sx, sy, sz = SAT_R * np.cos(sl), SAT_R * np.sin(sl), 0.0
    dx, dy, dz = px - sx, py - sy, pz - sz
    A, B = WGS_A + h * 1e3, WGS_B + h * 1e3
    qa = (dx * dx + dy * dy) / A**2 + dz * dz / B**2
    qb = 2 * ((sx * dx + sy * dy) / A**2 + sz * dz / B**2)
    qc = (sx * sx + sy * sy) / A**2 + sz * sz / B**2 - 1
    with np.errstate(invalid="ignore"):
        t = (-qb - np.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)      # perpotongan pertama dari satelit
    qlon, qlat, _ = to_lla.transform(sx + t * dx, sy + t * dy, sz + t * dz)
    return np.asarray(qlon), np.asarray(qlat)


def _fill_holes(g: np.ndarray, hole: np.ndarray) -> np.ndarray:
    pad = np.pad(g, 1, constant_values=np.nan)
    nb = np.stack([pad[1 + di:pad.shape[0] - 1 + di, 1 + dj:pad.shape[1] - 1 + dj]
                   for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj])
    nvalid = np.isfinite(nb).sum(0)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        med = np.nanmedian(nb, axis=0)
    out = g.copy()
    small = hole & (nvalid >= 5)
    out[small] = med[small]
    out[hole & ~small] = BEBAS_AWAN_K
    return out


def regrid_parallax(x, y, bt, lons, lats) -> tuple[np.ndarray, dict]:
    """Seperti regrid(), tetapi piksel awan dingin dipindah ke posisi sebenarnya (koreksi paralaks)."""
    from pyproj import Proj
    warm = np.where(bt < PLX_BT, np.nan, bt)
    base = regrid(x, y, bt, lons, lats)                 # untuk tahu sel mana yang berada di dalam ubin
    out = regrid(x, y, warm, lons, lats)                # piksel hangat tetap di tempatnya
    cold = np.isfinite(bt) & (bt < PLX_BT)
    info = {"piksel_dipindah": int(cold.sum())}
    if cold.any():
        p = Proj(proj="geos", h=SAT_H, lon_0=SAT_LON, sweep="y", a=WGS_A, b=WGS_B)
        ii, jj = np.nonzero(cold)
        lo, la = p(x[jj] * 1e-6 * SAT_H, y[ii] * 1e-6 * SAT_H, inverse=True)
        lo, la = np.asarray(lo), np.asarray(la)
        okp = np.isfinite(lo) & np.isfinite(la) & (np.abs(lo) < 360)
        ii, jj, lo, la = ii[okp], jj[okp], lo[okp], la[okp]
        v = bt[ii, jj]
        h = cloud_top_km(v)
        qlo, qla = parallax_shift(lo, la, h)
        # jejak piksel di permukaan (derajat), dari jarak antar-piksel di sekitar ubin
        dx = abs(x[1] - x[0]) * 1e-6 * SAT_H
        dy = abs(y[1] - y[0]) * 1e-6 * SAT_H
        lo2, _ = p(x[jj] * 1e-6 * SAT_H + dx, y[ii] * 1e-6 * SAT_H, inverse=True)
        _, la2 = p(x[jj] * 1e-6 * SAT_H, y[ii] * 1e-6 * SAT_H + dy, inverse=True)
        fw = np.nanmedian(np.abs(np.asarray(lo2) - lo))
        fh = np.nanmedian(np.abs(np.asarray(la2) - la))
        res = lons[1] - lons[0]
        rlat = lats[1] - lats[0]
        ny, nx = out.shape
        for oi in np.arange(-1, 2):
            for oj in np.arange(-1, 2):
                ci = np.rint((qla - lats[0]) / rlat).astype(int) + oi
                cj = np.rint((qlo - lons[0]) / res).astype(int) + oj
                inside = (ci >= 0) & (ci < ny) & (cj >= 0) & (cj < nx)
                # sel ikut jika pusatnya berada di dalam jejak piksel (atau sel pusat)
                cl = lons[0] + np.clip(cj, 0, nx - 1) * res
                ca = lats[0] + np.clip(ci, 0, ny - 1) * rlat
                inf = (np.abs(cl - qlo) <= max(fw / 2, res / 2)) & (np.abs(ca - qla) <= max(fh / 2, abs(rlat) / 2))
                sel = inside & (inf | ((oi == 0) & (oj == 0)))
                flat = np.full(out.size, np.inf)
                np.minimum.at(flat, ci[sel] * nx + cj[sel], v[sel])
                flat = flat.reshape(out.shape)
                hit = np.isfinite(flat)
                out[hit] = np.fmin(out[hit], flat[hit])
        # pergeseran rata-rata (km) untuk dilaporkan
        mlat = np.radians(la.mean())
        sx = (qlo - lo) * 111.32 * np.cos(mlat)
        sy = (qla - la) * 110.57
        info.update(geser_km_median=round(float(np.median(np.hypot(sx, sy))), 1),
                    geser_km_maks=round(float(np.max(np.hypot(sx, sy))), 1),
                    arah_timur_km=round(float(np.median(sx)), 1), arah_utara_km=round(float(np.median(sy)), 1))
    hole = np.isfinite(base) & ~np.isfinite(out)
    return _fill_holes(out, hole), info


def rain_rate(bt: np.ndarray) -> np.ndarray:
    """Auto-Estimator (Vicente dkk. 1998), mm/jam; awan lebih hangat dari 250 K dianggap tidak hujan."""
    with np.errstate(over="ignore", invalid="ignore"):
        r = 1.1183e11 * np.exp(-3.6382e-2 * np.power(bt, 1.2))
    r[~(bt < 250.0)] = 0.0
    return np.minimum(r, 100.0)


def classify(rate: np.ndarray, mask: np.ndarray) -> dict:
    v = rate[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"kelas": None}
    res = {"kelas": "tidak_hujan", "hujan_persen": round(float((v >= 1).mean() * 100), 1),
           "maks_mm_jam": round(float(v.max()), 1), "p95_mm_jam": round(float(np.percentile(v, 95)), 1)}
    for thr, k in KELAS:
        if (v >= thr).mean() >= AREA_MIN:
            res["kelas"] = k
            break
    else:
        if (v >= 1).mean() >= 0.01:
            res["kelas"] = "lokal"          # hujan di sebagian kecil wilayah (1-5 % luas)
    return res


# palet suhu puncak awan: hangat transparan, makin dingin makin pekat (abu -> biru -> hijau -> kuning -> merah -> ungu)
_STOPS = [(260, (200, 200, 200, 0)), (250, (190, 190, 200, 90)), (240, (120, 160, 230, 150)),
          (230, (40, 110, 220, 190)), (221, (60, 180, 80, 210)), (212, (240, 210, 40, 225)),
          (203, (230, 90, 30, 235)), (195, (170, 20, 120, 240)), (185, (90, 0, 90, 245))]


def colorize(bt: np.ndarray) -> np.ndarray:
    ts = np.array([s[0] for s in _STOPS], float)[::-1]
    cs = np.array([s[1] for s in _STOPS], float)[::-1]
    out = np.zeros(bt.shape + (4,), np.uint8)
    v = np.where(np.isfinite(bt), bt, 400.0)
    for c in range(4):
        out[..., c] = np.interp(v, ts, cs[:, c], left=cs[0, c], right=0).astype(np.uint8)
    out[v >= 260, 3] = 0
    return out


def _png(rgba: np.ndarray, path: Path) -> None:
    from PIL import Image
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def build_himawari(out: Path, now: datetime | None = None, client=None) -> dict:
    import httpx
    now = now or datetime.now(timezone.utc)
    own = client is None
    client = client or httpx.Client(timeout=120, headers={"User-Agent": "hujan-dan-api"})
    try:
        slots = him_slots(now, N_FRAMES, client)
        lons, lats = grid()
        frames, last, plx = [], None, None
        for n, (t, key) in enumerate(slots):
            r = client.get(f"{HIM_BUCKET}/{key}")
            r.raise_for_status()
            bt, plx = regrid_parallax(*read_tile(r.content), lons, lats)
            _png(colorize(bt), out / f"rt_him_{n}.png")
            frames.append({"waktu": t.isoformat(timespec="minutes"), "gambar": f"rt_him_{n}.png"})
            last = bt
    finally:
        if own:
            client.close()
    w, s, e, nn = SUMSEL_BBOX
    res = {"dibuat": now.isoformat(timespec="minutes"), "sumber": "Himawari-9 AHI kanal 13 (JMA, via NOAA Open Data AWS)",
           "batas": [[w, nn], [e, nn], [e, s], [w, s]], "bingkai": frames,
           "metode": "Laju hujan: Auto-Estimator (Vicente dkk. 1998) dari suhu puncak awan; perkiraan, bukan pengukuran. "
                     "Posisi awan dikoreksi paralaks (piksel < -20 degC, CTH dari laju susut 6,0 K/km, maks 16,5 km).",
           "paralaks": plx, "kelas_label": LABEL, "kelas_rentang": RENTANG, "wilayah": {"kab": {}, "kec": {}, "das": {}}}
    if last is not None:
        rate = rain_rate(last)
        for grp, regs in region_masks(lons, lats).items():
            for k, (nama, m) in regs.items():
                c = classify(rate, m)
                cold = last[m]
                c["awan_dingin_persen"] = round(float(np.nanmean(cold < 235.0) * 100), 1) if np.isfinite(cold).any() else None
                c["suhu_min_k"] = round(float(np.nanmin(cold)), 1) if np.isfinite(cold).any() else None
                res["wilayah"][grp][k] = {"nama": nama, **c}
                if grp == "kec":
                    res["wilayah"][grp][k]["k"] = k[:5]
    return res


# ---------------------------------------------------------------- FIRMS

def _parse_firms(text: str, sat: str, bbox=SUMSEL_BBOX) -> list[dict]:
    w, s, e, n = bbox
    feats = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            lat, lon = float(row["latitude"]), float(row["longitude"])
        except (KeyError, ValueError):
            continue
        if not (w <= lon <= e and s <= lat <= n):
            continue
        conf = (row.get("confidence") or "").strip().lower()
        if conf in ("l", "low") or (conf.isdigit() and int(conf) < 30):
            continue
        hhmm = (row.get("acq_time") or "0").strip().zfill(4)
        t = datetime.strptime(f"{row['acq_date'].strip()} {hhmm}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
        frp = row.get("frp")
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 4), round(lat, 4)]},
                      "properties": {"waktu": t.isoformat(timespec="minutes"), "satelit": sat,
                                     "frp": float(frp) if frp not in (None, "") else None, "keyakinan": conf,
                                     "siang_malam": (row.get("daynight") or "").strip()[:1]}})
    return feats


def build_hotspots(client=None) -> dict:
    import httpx
    from .ingest import firms
    feats, ok, gagal = [], [], []
    key = os.environ.get("FIRMS_MAP_KEY")
    with httpx.Client(timeout=120, headers={"User-Agent": "hujan-dan-api"}, follow_redirects=True) as c:
        if key:
            for src, name in (("firms_viirs_snpp", "VIIRS S-NPP"), ("firms_viirs_noaa20", "VIIRS NOAA-20")):
                try:
                    r = c.get(firms.area_url(key, firms.SOURCES[src], days=1))
                    r.raise_for_status()
                    feats += _parse_firms(r.text, name)
                    ok.append(name)
                except Exception as ex:  # noqa: BLE001
                    gagal.append(f"{name}: {ex}")
        else:
            for name, url in FIRMS_24H:
                try:
                    r = c.get(url)
                    r.raise_for_status()
                    feats += _parse_firms(r.text, name)
                    ok.append(name)
                except Exception as ex:  # noqa: BLE001
                    gagal.append(f"{name}: {type(ex).__name__}")
    _tag_kab(feats)
    feats = [f for f in feats if f["properties"].get("k")]      # hanya di dalam Sumsel
    return {"type": "FeatureCollection", "features": feats, "sumber": ok, "gagal": gagal,
            "status_label": "langsung" if ok else "tidak_ada_data",
            "dibuat": datetime.now(timezone.utc).isoformat(timespec="minutes")}


def _tag_kab(feats: list[dict]) -> None:
    from shapely import STRtree
    from shapely.geometry import Point, shape

    p = DATA / "base" / "sumsel_kabkota.geojson"
    if not feats or not p.exists():
        return
    kab = json.loads(p.read_text(encoding="utf-8"))["features"]
    geoms = [shape(f["geometry"]) for f in kab]
    tree = STRtree(geoms)
    for f in feats:
        pt = Point(f["geometry"]["coordinates"])
        hit = [i for i in tree.query(pt) if geoms[i].contains(pt)]
        f["properties"]["k"] = kab[hit[0]]["properties"]["kode"] if hit else None


# ---------------------------------------------------------------- PARDIG 24 jam

def pardig_frames(now: datetime | None = None, hours: int = 24):
    """Frame PARDIG per jam (mm/jam) mundur dari frame terbaru: (akhir, [waktu], [frame|None], jendela)."""
    import httpx

    from .ingest import pardig
    from .ingest.http import USER_AGENT
    now = (now or datetime.now(timezone.utc)).replace(second=0, microsecond=0)
    w, s, e, n = SUMSEL_BBOX
    win = pardig.Window.from_bbox(w, s, e, n)
    with httpx.Client(timeout=120, headers={"User-Agent": USER_AGENT}) as c:
        t = now.replace(minute=now.minute - now.minute % 15)
        end = None
        for k in range(0, 4 * 14):          # cari frame terbaru sampai 14 jam ke belakang
            tt = t - timedelta(minutes=15 * k)
            if pardig.live_frame(tt, win, c) is not None:
                end = tt
                break
        if end is None:
            return None
        from concurrent.futures import ThreadPoolExecutor
        times = [end - timedelta(hours=h) for h in range(hours)]
        with ThreadPoolExecutor(8) as ex:
            frames = list(ex.map(lambda tt: pardig.live_frame(tt, win, c), times))
    return end, times, frames, win


def build_pardig(out: Path, now: datetime | None = None, hours: int = 24, fr=None) -> dict | None:
    """Hujan 24 jam (mm) dari frame PARDIG per jam, berakhir di frame terbaru yang sudah terbit."""
    from .ingest import pardig
    fr = fr or pardig_frames(now, hours)
    if fr is None:
        return None
    end, times, frames, win = fr
    frames = frames[:hours]
    got = [f for f in frames if f is not None]
    if len(got) < 0.75 * hours:
        return None
    total = np.nanmean(np.stack(got), axis=0) * hours          # mm, laju rata-rata x jam
    # grid PARDIG selatan->utara; balik agar baris pertama = utara
    total = total[::-1]
    lats = win.lats[::-1]
    lons = win.lons
    masks = region_masks(lons, lats, res=pardig.RES)
    res = {"dibuat": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "mulai": (end - timedelta(hours=hours)).isoformat(timespec="minutes"), "akhir": end.isoformat(timespec="minutes"),
           "frame": len(got), "sumber": "PARDIG (Google), CC BY 4.0; belum dikoreksi bias",
           "batas": [[float(lons[0] - 0.05), float(lats[0] + 0.05)], [float(lons[-1] + 0.05), float(lats[0] + 0.05)],
                     [float(lons[-1] + 0.05), float(lats[-1] - 0.05)], [float(lons[0] - 0.05), float(lats[-1] - 0.05)]],
           "gambar": "rt_pardig.png", "wilayah": {"kab": {}, "kec": {}, "das": {}}}
    for grp, regs in masks.items():
        for k, (nama, m) in regs.items():
            v = total[m]
            v = v[np.isfinite(v)]
            if v.size:
                res["wilayah"][grp][k] = {"nama": nama, "rata_mm": round(float(v.mean()), 1), "maks_mm": round(float(v.max()), 1)}
    # warna hujan 24 jam: 0-5 transparan, 5-20 biru muda, 20-50 biru, 50-100 ungu, >100 merah
    ts = np.array([0, 5, 20, 50, 100, 150], float)
    cs = np.array([(0, 0, 0, 0), (160, 210, 250, 120), (70, 140, 230, 170), (40, 60, 200, 200), (140, 40, 180, 220), (200, 20, 40, 235)], float)
    v = np.where(np.isfinite(total), total, 0)
    rgba = np.stack([np.interp(v, ts, cs[:, i]) for i in range(4)], -1).astype(np.uint8)
    _png(rgba, out / "rt_pardig.png")
    return res


# ---------------------------------------------------------------- kiriman air hujan dari hulu ke Palembang

KIRIMAN_JAM = 168          # hujan 7 hari terakhir
BIN_JAM = 6


def subdas_masks(lons, lats, res) -> dict:
    """Mask sub-DAS Musi (HydroBASINS lv 8) pada grid; sub-DAS kecil tanpa piksel memakai sel pusatnya."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    p = DATA / "base" / "das_sumsel_web.geojson"
    tr = from_origin(lons[0] - res / 2, lats[0] + res / 2, res, res)
    shape = (len(lats), len(lons))
    out = {}
    for f in json.loads(p.read_text(encoding="utf-8"))["features"]:
        if f["properties"].get("das_utama") != "DAS Musi":
            continue
        m = rasterize([f["geometry"]], out_shape=shape, transform=tr, fill=0, default_value=1).astype(bool)
        if not m.any():
            m = rasterize([f["geometry"]], out_shape=shape, transform=tr, fill=0, default_value=1, all_touched=True).astype(bool)
        if m.any():
            out[f["properties"]["kode"]] = m
    return out


def build_kiriman(fr, now: datetime | None = None) -> dict | None:
    """Hujan per sub-DAS Musi digeser sebesar waktu tempuhnya: kapan air hujan dari hulu tiba di Palembang.

    Volume = laju hujan PARDIG (sampel per jam) x luas sub-DAS, dalam juta m3 hujan (bukan debit:
    sebagian meresap atau menguap). Waktu tempuh dari analysis/waktu_tempuh.py (jarak alur / celerity).
    """
    from .analysis import waktu_tempuh as wt
    from .ingest import pardig
    pj = DATA / "banjir" / "jarak_alur_musi.json"
    if fr is None or not pj.exists():
        return None
    jar = json.loads(pj.read_text(encoding="utf-8"))["sub_das"]
    kal = wt.load_kalibrasi(DATA)
    end, times, frames, win = fr
    lats, lons = win.lats[::-1], win.lons
    masks = subdas_masks(lons, lats, pardig.RES)
    now = now or datetime.now(timezone.utc)
    # bin 6 jam mulai pukul 00/06/12/18 WIB (17/23/05/11 UTC), dari ±24 jam lalu
    base = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=24)
    t0 = base - timedelta(hours=(base.hour - 17) % BIN_JAM)
    nbin = (24 + 8 * 24) // BIN_JAM                        # dari 24 jam lalu sampai 8 hari ke depan
    tiba = np.zeros(nbin)
    asal = [dict() for _ in range(nbin)]
    sub = {}
    for k, m in masks.items():
        v = jar.get(k)
        if not v:
            continue
        T = wt.travel_hours(v["jarak_km"], kal)
        luas = float(v["luas_km2"] or 0)
        h24 = h7 = 0.0
        for t, f in zip(times, frames):
            if f is None:
                continue
            r = float(np.nanmean(f[::-1][m]))                # mm/jam rata-rata sub-DAS
            if not np.isfinite(r) or r <= 0:
                continue
            age = (end - t).total_seconds() / 3600
            h7 += r
            if age < 24:
                h24 += r
            vol = r * luas / 1000.0                          # mm x km2 = 1000 m3 -> juta m3
            b = int(((t + timedelta(hours=T)) - t0).total_seconds() // (BIN_JAM * 3600))
            if 0 <= b < nbin:
                tiba[b] += vol
                asal[b][k] = asal[b].get(k, 0.0) + vol
        sub[k] = {"nama": v["nama"], "jam": round(T, 1), "jarak_km": v["jarak_km"],
                  "hujan_24j_mm": round(h24, 1), "hujan_7h_mm": round(h7, 1)}
    n_ok = sum(f is not None for f in frames)
    bins = []
    for i in range(nbin):
        top = sorted(asal[i].items(), key=lambda kv: -kv[1])[:3]
        bins.append({"mulai": (t0 + timedelta(hours=i * BIN_JAM)).isoformat(timespec="minutes"),
                     "juta_m3": round(float(tiba[i]), 2), "asal": [[k, round(x, 2)] for k, x in top]})
    return {"dibuat": now.isoformat(timespec="minutes"), "hujan_sampai": end.isoformat(timespec="minutes"),
            "jam_hujan": len(times), "frame": n_ok, "bin_jam": BIN_JAM, "sekarang": now.isoformat(timespec="minutes"),
            "kalibrasi": {k: kal.get(k) for k in ("celerity_ms", "jeda_jam", "sumber")},
            "catatan": "Volume hujan (bukan debit) per sub-DAS DAS Musi, digeser sebesar waktu tempuh ke Palembang. "
                       "Hujan PARDIG belum dikoreksi bias; waktu tempuh perkiraan (jarak alur / kecepatan gelombang banjir).",
            "bin": bins, "sub_das": sub}


# ---------------------------------------------------------------- utama

def main(out: str | Path | None = None, sumber: tuple[str, ...] = ("himawari", "firms", "pardig")) -> dict:
    out = Path(out or os.environ.get("HDA_PRODUCTS_DIR") or _REPO / "frontend" / "public" / "data")
    out.mkdir(parents=True, exist_ok=True)
    hasil = {}

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    if "himawari" in sumber:
        try:
            h = build_himawari(out)
            save("rt_himawari.json", h)
            hasil["himawari"] = h["bingkai"][-1]["waktu"] if h["bingkai"] else None
        except Exception as ex:  # noqa: BLE001
            hasil["himawari"] = f"gagal: {ex}"
    if "firms" in sumber:
        hs = build_hotspots()
        save("rt_hotspots.geojson", hs)
        hasil["titik_panas"] = len(hs["features"]) if hs["sumber"] else f"gagal: {hs['gagal']}"
    if "pardig" in sumber:
        fr = None
        try:
            fr = pardig_frames(hours=KIRIMAN_JAM)
            p = build_pardig(out, fr=fr)
            if p:
                save("rt_pardig.json", p)
            hasil["pardig"] = p["akhir"] if p else "belum ada frame"
        except Exception as ex:  # noqa: BLE001
            hasil["pardig"] = f"gagal: {ex}"
        try:
            k = build_kiriman(fr)
            if k:
                save("rt_kiriman.json", k)
            hasil["kiriman"] = max(k["bin"], key=lambda b: b["juta_m3"])["mulai"] if k else "tidak ada"
        except Exception as ex:  # noqa: BLE001
            hasil["kiriman"] = f"gagal: {ex}"
    return hasil


if __name__ == "__main__":
    import sys
    print(main(sumber=tuple(sys.argv[1:]) or ("himawari", "firms", "pardig")))
