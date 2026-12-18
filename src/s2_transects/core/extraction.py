import os
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box
from pyproj import Transformer
from rasterio.session import AWSSession
from rasterio.transform import rowcol
from rasterio.windows import Window
from tqdm import tqdm
import typer

try:  # optional: load credentials from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# e.g. T18SVF_20190101T154619_B02_10m.jp2
BAND_RE = re.compile(r"_(B(?:0[1-9]|1[0-2]|8A)|SCL|AOT|WVP)_(\d+)m\.jp2$")
# e.g. S2B_MSIL2A_20190101T154619_N0211_R054_T18SVF_20190101T200000
PRODUCT_RE = re.compile(r"(S2[ABC]_MSIL2A_(\d{8}T\d{6})_N(\d{4})_R\d{3}_T\w{5}_\d{8}T\d{6})")
NON_REFLECTANCE = {"SCL", "AOT", "WVP"}
DEFAULT_ENDPOINT = "eodata.dataspace.copernicus.eu"
S3_BUCKET = "eodata"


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



def s3_settings():
    '''
    S3 source: eodag search (metadata only) + band listing + GDAL /vsis3/ config

    '''
    def get(name, default=None):
        return os.environ.get(name) or os.environ.get(name) or default

    key, secret = get("AWS_ACCESS_KEY_ID"), get("AWS_SECRET_ACCESS_KEY")
    if not (key and secret):
        raise SystemExit(f"Missing AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY "
                         "(or the standard AWS_* names) in the environment / .env")
    endpoint = get("AWS_S3_ENDPOINT", DEFAULT_ENDPOINT)
    endpoint = re.sub(r"^https?://", "", endpoint).rstrip("/")  # GDAL wants the bare host
    return dict(key=key, secret=secret, endpoint=endpoint, region=get("AWS_DEFAULT_REGION"))


def s3_env(cfg):
    """
    GDAL options for /vsis3/ (rasterio.Env is thread-local: enter it inside each worker).
    rasterio refuses AWS_* credentials passed as plain options, so they go through an AWSSession.
    """
    session = AWSSession(aws_access_key_id=cfg["key"], aws_secret_access_key=cfg["secret"],
                         region_name=cfg["region"], endpoint_url=cfg["endpoint"])
    return rasterio.Env(
        session=session,
        AWS_VIRTUAL_HOSTING="FALSE",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2",
        GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="1", VSI_CACHE="TRUE",
    )


def make_s3_client(cfg):
    import boto3
    return boto3.client("s3", endpoint_url=f"https://{cfg['endpoint']}",
                        aws_access_key_id=cfg["key"], aws_secret_access_key=cfg["secret"],
                        region_name=cfg["region"])


def search_titles(args, bbox_wkt):
    """Search with eodag (metadata only, nothing is downloaded) and return product titles."""
    from eodag import EODataAccessGateway

    extra = {"grid:code": f"MGRS-{args.tile}"} if args.tile else {}
    dag = EODataAccessGateway()
    results = dag.search_all(provider=args.provider, collection=args.collection,
                             geom=bbox_wkt, start=args.start, end=args.end, **extra)
    titles = set()
    for p in results:
        t = p.properties.get("title") or p.properties.get("id")
        if t:
            titles.add(str(t).removesuffix(".SAFE"))
    valid = sorted(t for t in titles if PRODUCT_RE.search(t))
    if len(valid) < len(titles):
        print(f"Ignoring {len(titles) - len(valid)} product(s) that are not S2 L2A")
    return valid


# Operational products live under L2A/, reprocessed Collection-1 products (baseline N0500,
# some N0510) under L2A_N0500/. The title alone does not tell which, so we try both.
S3_ROOTS = ("L2A", "L2A_N0500")


def list_bands_s3(client, title):
    """{band: '/vsis3/eodata/...'} for one product, finest resolution per band."""
    title = title.removesuffix(".SAFE")
    m = PRODUCT_RE.search(title)
    d, baseline = m.group(2), m.group(3)  # sensing date e.g. 20200101T154619, baseline e.g. 0500
    roots = S3_ROOTS[::-1] if baseline == "0500" else S3_ROOTS  # likeliest root first
    for root in roots:
        prefix = f"Sentinel-2/MSI/{root}/{d[:4]}/{d[4:6]}/{d[6:8]}/{title}.SAFE/"
        found = {}
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                b = BAND_RE.search(obj["Key"])
                if b and (b.group(1) not in found or int(b.group(2)) < found[b.group(1)][0]):
                    found[b.group(1)] = (int(b.group(2)), f"/vsis3/{S3_BUCKET}/{obj['Key']}")
        if found:
            return {k: v[1] for k, v in found.items()}
    return {}


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
_tl = threading.local()


def get_transformer(crs_wkt):
    """pyproj Transformers are not thread-safe: one cache per thread."""
    cache = getattr(_tl, "transformers", None)
    if cache is None:
        cache = _tl.transformers = {}
    if crs_wkt not in cache:
        cache[crs_wkt] = Transformer.from_crs(4326, crs_wkt, always_xy=True)
    return cache[crs_wkt]


def sample_band(path, lon, lat):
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


def extract_product(prod, bands, base, lon, lat):
    m = PRODUCT_RE.search(prod)
    date = pd.to_datetime(m.group(2), format="%Y%m%dT%H%M%S")
    baseline = int(m.group(3))

    df = base.copy()
    df["date"] = date
    df["product"] = prod
    for band, path in sorted(bands.items()):
        vals = sample_band(path, lon, lat)
        df[band] = vals
    return df.dropna(subset=list(bands), how="all")  # drop points outside tile / nodata


def run(source, data_dir, transects_path, id_col, step, outdir, eodag_search, site):

    # sample points along transect
    pts = make_sample_points(transects_path, step, id_col)
    lon, lat = pts["lon"].to_numpy(), pts["lat"].to_numpy()
    base = pts[["transect_id", "dist_m", "geometry"]]
    print(f"{len(pts)} sample points on {pts.transect_id.nunique()} transects")

    cfg = client = None
    if source == "local":
        if not data_dir.exists():
            raise typer.Exit("data-dir doaes not exist. However it is required with source 'local'")
        # find products local
        items = sorted(find_products(data_dir).items())
    else:
        if not (eodag_search.start and eodag_search.end):
            raise typer.Exit("start and end are required with source 's3'")
        cfg = s3_settings()
        client = make_s3_client(cfg)
        pad = 0.01  # degrees around the transects
        bbox = box(lon.min() - pad, lat.min() - pad, lon.max() + pad, lat.max() + pad)
        items = [(t, None) for t in search_titles(eodag_search, bbox.wkt)]  # bands listed in workers
    print(f"{len(items)} products to process")
    workers = 4 if source == "s3" else 1

    def run_extraction(prod, bands):
        if cfg is None:
            return extract_product(prod, bands, base, lon, lat)
        with s3_env(cfg):  # GDAL config is thread-local
            bands = bands or list_bands_s3(client, prod)
            if not bands:
                raise RuntimeError("no band file found on S3 (looked under L2A/ and L2A_N0500/)")
            return extract_product(prod, bands, base, lon, lat)

    chunks, failed = [], []
    ex = ThreadPoolExecutor(max_workers=workers)
    futures = {ex.submit(run_extraction, prod, bands): prod for prod, bands in items}
    try:
        for fut in tqdm(as_completed(futures), total=len(futures)):
            try:
                df = fut.result()
            except Exception as e:  # keep going: one bad product must not kill the run
                failed.append((futures[fut], repr(e)))
                continue
            if len(df):
                chunks.append(df)
        ex.shutdown()
    except KeyboardInterrupt:
        print("\nInterrupted: saving what has been extracted so far")
        ex.shutdown(wait=False, cancel_futures=True)

    if failed:
        fpath = outdir.with_suffix(".failed.txt")
        fpath.write_text("\n".join(f"{p}\t{e}" for p, e in sorted(failed)))
        print(f"{len(failed)} product(s) failed, listed in {fpath} (e.g. {failed[0][0]}: {failed[0][1]})")

    if not chunks:
        raise SystemExit("No sample point fell inside any product.")

    result = gpd.GeoDataFrame(pd.concat(chunks, ignore_index=True), crs=4326)
    result = result.sort_values(["transect_id", "date", "dist_m"]).reset_index(drop=True)

    # save to geopackage and geoparquet
    # f_gpkg = outdir / f's2_transects_{site}.gpkg'
    f_out_parquet = outdir / f's2_transects_{site}.parquet'
    # result.to_file(f_gpkg, layer='s2_transects', driver="GPKG", engine="pyogrio")
    print(f"Saved {len(result)} rows to parquet file {f_out_parquet}")
    result.to_parquet(f_out_parquet)

