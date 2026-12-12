"""Waktu tempuh air hujan dari sub-DAS di hulu sampai Palembang (DAS Musi).

Langkah:
1. Jaringan sungai OSM (data/base/sungai_sumsel.geojson) dijadikan graf; ujung garis yang terputus
   disambung ke simpul terdekat (<= 1 km) di komponen lain.
2. Jarak alur tiap simpul ke Palembang dihitung dengan Dijkstra.
3. Tiap sub-DAS HydroBASINS level 8 di DAS Musi mendapat jarak alur wakil = median jarak simpul
   sungai di dalamnya. Sub-DAS tanpa sungai di peta OSM (atau yang sebagian besar di luar Sumsel)
   ditambah jarak dari pusatnya ke sub-DAS hilirnya x faktor kelokan 1,3.
4. Waktu tempuh = jeda lereng + jarak / kecepatan gelombang banjir (celerity). Kedua parameter
   dikalibrasi dengan debit GloFAS (scripts/kalibrasi_celerity.py) dan nanti data muka air dermaga.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PALEMBANG = (104.76, -2.99)           # Musi di sekitar Jembatan Ampera
KELOKAN = 1.3
SNAP_KM = 1.0
# nilai awal sebelum kalibrasi: jeda lereng 12 jam, celerity 1,0 m/s (86 km/hari)
DEFAULT = {"jeda_jam": 12.0, "celerity_ms": 1.0, "sumber": "nilai awal (belum dikalibrasi)"}
PITA = [(24, "<= 1 hari"), (48, "1-2 hari"), (72, "2-3 hari"), (120, "3-5 hari"), (1e9, "> 5 hari")]


def _km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat = np.radians((a[:, 1] + b[:, 1]) / 2)
    return np.hypot((a[:, 0] - b[:, 0]) * 111.32 * np.cos(lat), (a[:, 1] - b[:, 1]) * 110.57)


def river_distance(sungai: dict, outlet=PALEMBANG) -> tuple[np.ndarray, np.ndarray]:
    """-> (xy simpul, jarak alur km ke outlet; inf bila tidak terhubung)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    lines = []
    for f in sungai["features"]:
        g = f["geometry"]
        for c in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            if len(c) >= 2:
                lines.append(np.asarray(c, float)[:, :2])
    allp = np.concatenate(lines)
    xy, inv = np.unique(np.round(allp, 6), axis=0, return_inverse=True)
    inv = inv.ravel()
    rows, cols, w, ends, off = [], [], [], [], 0
    for L in lines:
        idx = inv[off:off + len(L)]
        off += len(L)
        rows.append(idx[:-1]); cols.append(idx[1:]); w.append(_km(L[:-1], L[1:]) + 1e-6)
        ends += [idx[0], idx[-1]]
    n = len(xy)
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    _, lab = connected_components(G, directed=False)
    scale = np.array([111.32 * np.cos(np.radians(outlet[1])), 110.57])
    tree = cKDTree(xy * scale)
    er, ec, ew = [], [], []
    for e in set(ends):
        dd, ii = tree.query(xy[e] * scale, k=30, distance_upper_bound=SNAP_KM)
        for d, j in zip(np.atleast_1d(dd), np.atleast_1d(ii)):
            if np.isfinite(d) and j < n and lab[j] != lab[e]:
                er.append(e); ec.append(j); ew.append(d + 1e-6)
                break
    G = G + coo_matrix((ew, (er, ec)), shape=(n, n)).tocsr()
    src = int(np.argmin(np.hypot(xy[:, 0] - outlet[0], xy[:, 1] - outlet[1])))
    return xy, dijkstra(G, directed=False, indices=src)


def subdas_distance(das: dict, xy: np.ndarray, dist: np.ndarray, das_utama: str = "DAS Musi") -> dict:
    from shapely import contains_xy
    from shapely.geometry import shape

    feats = [f for f in das["features"] if f["properties"].get("das_utama") == das_utama]
    geom = {f["properties"]["kode"]: shape(f["geometry"]) for f in feats}
    prop = {f["properties"]["kode"]: f["properties"] for f in feats}
    fin = np.isfinite(dist)
    out = {}
    for k, g in geom.items():
        m = contains_xy(g, xy[:, 0], xy[:, 1]) & fin
        d = dist[m]
        if d.size >= 5:
            i = int(np.argmin(np.where(m, dist, np.inf)))
            out[k] = {"jarak_km": float(np.median(d)), "min_km": float(d.min()), "maks_km": float(d.max()),
                      "outlet": [round(float(xy[i, 0]), 5), round(float(xy[i, 1]), 5)], "simpul": int(m.sum())}
    # tambahan untuk bagian di luar jaringan (luar Sumsel atau tanpa sungai OSM), dari hilir ke hulu
    order = sorted(geom, key=lambda k: -prop[k].get("hulu_km2", 0))
    for _ in range(3):
        for k in order:
            p = prop[k]
            nd = str(p.get("next_down") or "0")
            porsi = float(p.get("porsi_sumsel") or 1)
            if k in out and porsi >= 0.9:
                continue
            if k not in out and nd in out:
                c = geom[k].centroid
                ref = geom[nd]
                d = ref.boundary.distance(c) * 111.0 * KELOKAN
                out[k] = {"jarak_km": out[nd]["maks_km"] + d, "min_km": out[nd]["maks_km"], "maks_km": out[nd]["maks_km"] + 2 * d,
                          "outlet": None, "simpul": 0, "perkiraan": True}
            elif k in out and porsi < 0.9 and not out[k].get("ditambah"):
                # bagian di luar Sumsel: geser wakil ke arah pusat seluruh sub-DAS
                outside = 1 - porsi
                c = geom[k].centroid
                pts = xy[contains_xy(geom[k], xy[:, 0], xy[:, 1]) & fin]
                if len(pts):
                    off = np.hypot(*(pts.mean(0) - [c.x, c.y])) * 111.0 * KELOKAN
                    out[k]["jarak_km"] += outside * 2 * off
                    out[k]["maks_km"] += 2 * off
                    out[k]["ditambah"] = True
    for k in out:
        for f in ("jarak_km", "min_km", "maks_km"):
            out[k][f] = round(out[k][f], 1)
        out[k]["nama"] = prop[k].get("sungai") or f"Sub-DAS {k[-4:]}"
        out[k]["luas_km2"] = prop[k].get("luas_km2")
    return out


def travel_hours(jarak_km: float, kal: dict | None = None) -> float:
    kal = kal or DEFAULT
    return float(kal["jeda_jam"]) + jarak_km * 1000.0 / float(kal["celerity_ms"]) / 3600.0


def pita(jam: float) -> str:
    for lim, lab in PITA:
        if jam <= lim:
            return lab
    return PITA[-1][1]


def load_kalibrasi(data_dir: Path) -> dict:
    p = data_dir / "banjir" / "celerity.json"
    if p.exists():
        k = json.loads(p.read_text(encoding="utf-8"))
        if k.get("celerity_ms") and k.get("jeda_jam") is not None:
            return k
    return dict(DEFAULT)


def main(data_dir: Path) -> dict:
    sungai = json.loads((data_dir / "base" / "sungai_sumsel.geojson").read_text(encoding="utf-8"))
    das = json.loads((data_dir / "base" / "das_sumsel.geojson").read_text(encoding="utf-8"))
    xy, dist = river_distance(sungai)
    res = {"outlet": {"nama": "Palembang (Jembatan Ampera)", "lonlat": list(PALEMBANG)},
           "metode": "Jarak alur Dijkstra pada jaringan sungai OSM; median jarak simpul sungai per sub-DAS HydroBASINS level 8.",
           "sub_das": subdas_distance(das, xy, dist)}
    out = data_dir / "banjir"
    out.mkdir(parents=True, exist_ok=True)
    (out / "jarak_alur_musi.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
