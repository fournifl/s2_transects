import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol
from rasterio.windows import Window
from tqdm import tqdm


# e.g. T18SVF_20190101T154619_B02_10m.jp2
BAND_RE = re.compile(r"_(B(?:0[1-9]|1[0-2]|8A)|SCL|AOT|WVP)_(\d+)m\.jp2$")
# e.g. S2B_MSIL2A_20190101T154619_N0211_R054_T18SVF_20190101T200000
PRODUCT_RE = re.compile(r"(S2[ABC]_MSIL2A_(\d{8}T\d{6})_N(\d{4})_R\d{3}_T\w{5}_\d{8}T\d{6})")
NON_REFLECTANCE = {"SCL", "AOT", "WVP"}


def make_sample_points(transects_path, step, id_col):
    '''
    Sample points along the transects
    '''
    gdf = gpd.read_file(transects_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    if id_col is None:
        id_col = "transect_id" if "transect_id" in gdf.columns else None
    ids = gdf[id_col] if id_col else pd.Series(gdf.index, name="transect_id")

    # work in a local UTM CRS so that `step` is in metres
    utm = gdf.to_crs(4326).estimate_utm_crs()
    lines = gdf.to_crs(utm).geometry

    rows = []
    for tid, line in zip(ids, lines):
        for d in np.arange(0, line.length + 1e-9, step):
            p = line.interpolate(d)
            rows.append((tid, d, p.x, p.y))
    pts = pd.DataFrame(rows, columns=["transect_id", "dist_m", "x", "y"])
    pts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.x, pts.y), crs=utm).to_crs(4326)
    pts["lon"], pts["lat"] = pts.geometry.x, pts.geometry.y
    return pts.drop(columns=["x", "y"])


def find_products(data_dir):
    '''
    Find the bands of each product

    :return: {product_name: {band: path}} using the finest resolution of each band.
    '''
    found = defaultdict(dict)  # product -> band -> (res, path)
    for path in Path(data_dir).rglob("*.jp2"):
        b = BAND_RE.search(path.name)
        p = PRODUCT_RE.search(str(path))
        if not (b and p):
            continue
        band, res = b.group(1), int(b.group(2))
        prod = p.group(1)
        if band not in found[prod] or res < found[prod][band][0]:
            found[prod][band] = (res, path)
    return {prod: {b: v[1] for b, v in bands.items()} for prod, bands in found.items()}

@lru_cache(maxsize=None)
def get_transformer(crs_wkt):
    return Transformer.from_crs(4326, crs_wkt, always_xy=True)


def sample_band(path, lon, lat):
    '''
    sampling
    '''
    """Nearest-pixel values of one band at the given lon/lat (NaN outside / nodata)."""
    out = np.full(len(lon), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        x, y = get_transformer(src.crs.to_wkt()).transform(lon, lat)
        rows, cols = rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        if not inside.any():
            return out
        r0, r1 = rows[inside].min(), rows[inside].max() + 1
        c0, c1 = cols[inside].min(), cols[inside].max() + 1
        arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))  # one read per band
        vals = arr[rows[inside] - r0, cols[inside] - c0].astype("float32")
        vals[vals == 0] = np.nan  # 0 = nodata in S2 L2A
        out[inside] = vals
    return out



def run(data_dir: Path, transects_path: Path, step: int, site: str, outdir: Path, id_col=None):

    # sample points along transect
    pts = make_sample_points(transects_path, step, id_col)
    lon, lat = pts["lon"].to_numpy(), pts["lat"].to_numpy()
    print(f"{len(pts)} sample points on {pts.transect_id.nunique()} transects")

    # find products
    products = find_products(data_dir)
    print(f"{len(products)} products found")

    # data extraction
    chunks = []
    for prod, bands in tqdm(sorted(products.items())):
        m = PRODUCT_RE.search(prod)
        date = pd.to_datetime(m.group(2), format="%Y%m%dT%H%M%S")
        # baseline = int(m.group(3))

        df = pts[["transect_id", "dist_m", "geometry"]].copy()
        df["date"] = date
        df["product"] = prod
        for band, path in sorted(bands.items()):
            vals = sample_band(path, lon, lat)
            # if args.reflectance and band not in NON_REFLECTANCE:
            #     offset = 1000.0 if baseline >= 400 else 0.0
            #     vals = (vals - offset) / 10000.0
            df[band] = vals

        band_cols = list(bands)
        df = df.dropna(subset=band_cols, how="all")  # drop points outside tile / nodata
        if len(df):
            chunks.append(df)

    if not chunks:
        raise SystemExit("No sample point fell inside any product.")

    # save
    f_out = outdir / f's2_transects_{site}.gpkg'
    result = gpd.GeoDataFrame(pd.concat(chunks, ignore_index=True), crs=4326)
    result = result.sort_values(["transect_id", "date", "dist_m"]).reset_index(drop=True)
    result.to_file(f_out, layer='s2_transects', driver="GPKG", engine="pyogrio")
    print(f"Saved {len(result)} rows to {f_out} (layer 's2_transects')")

    '''
    g = gpd.read_file(f_out)
    # d0 = g["date"].iloc[0]
    # s = g[(g.transect_id == g.transect_id.iloc[0]) & (g.date == d0)]
    s = g[(g.transect_id == g.transect_id.iloc[0])]
    plt.plot(s['dist_m'], s["B03"])
    # s.plot(x="dist_m", y=["B02"])
    plt.show()
    '''

    return
