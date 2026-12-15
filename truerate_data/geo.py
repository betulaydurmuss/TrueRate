"""Location helpers: Google place ids carry an S2 cell, which gives an approximate coordinate."""
import json
from pathlib import Path

import numpy as np
import s2sphere
from shapely import STRtree, points
from shapely.geometry import shape

GEO_DIR = Path(__file__).resolve().parents[1] / "data" / "geo"
NEAREST_LIMIT_DEG = 0.03  # about 3 km, catches coastal points that fall just outside simplified borders


def place_id_to_latlng(place_id):
    try:
        cell = int(str(place_id).split(":")[0], 16)
        ll = s2sphere.CellId(cell).to_lat_lng()
    except (ValueError, OverflowError):
        return None, None
    lat, lng = ll.lat().degrees, ll.lng().degrees
    if not (35.5 <= lat <= 42.5 and 25.5 <= lng <= 45.0):
        return None, None
    return round(lat, 5), round(lng, 5)


def _load(name):
    with open(GEO_DIR / name, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    return [shape(f["geometry"]) for f in feats], [f["properties"]["shapeName"] for f in feats]


class Locator:
    def __init__(self):
        prov_geoms, prov_names = _load("tur_ADM1.geojson")
        dist_geoms, dist_names = _load("tur_ADM2.geojson")
        prov_tree = STRtree(prov_geoms)
        reps = points([g.representative_point().coords[0] for g in dist_geoms])
        owner = [prov_tree.query(p, predicate="within") for p in reps]
        self.dist_prov = [prov_names[o[0]] if len(o) else None for o in owner]
        self.dist_names = [n.replace(" merkez", "").replace(" Merkez", "") for n in dist_names]
        self.prov_names = prov_names
        self.dist_tree = STRtree(dist_geoms)
        self.prov_tree = prov_tree

    def locate(self, lats, lngs):
        """Returns (province, district) lists for coordinate arrays; None where unknown."""
        lats = np.asarray(lats, dtype="float64")
        lngs = np.asarray(lngs, dtype="float64")
        provs = [None] * len(lats)
        dists = [None] * len(lats)
        ok = ~(np.isnan(lats) | np.isnan(lngs))
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return provs, dists
        pts = points(np.column_stack([lngs[idx], lats[idx]]))
        d_idx, d_dist = self.dist_tree.query_nearest(pts, max_distance=NEAREST_LIMIT_DEG, return_distance=True)
        seen = set()
        for i, j in zip(d_idx[0], d_idx[1]):
            if i in seen:
                continue
            seen.add(i)
            k = idx[i]
            dists[k] = self.dist_names[j]
            provs[k] = self.dist_prov[j]
        missing = [i for i in range(len(idx)) if i not in seen]
        if missing:
            p_idx = self.prov_tree.query_nearest(pts[missing], max_distance=NEAREST_LIMIT_DEG)
            for i, j in zip(p_idx[0], p_idx[1]):
                provs[idx[missing[i]]] = self.prov_names[j]
        return provs, dists
