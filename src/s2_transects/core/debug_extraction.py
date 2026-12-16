#!/usr/bin/env python
"""Independent check of extract_s2_transects.py on real data.

For one acquisition, re-reads a few extracted points with rasterio.sample (a completely
different code path) and compares with the values stored in the GeoPackage.

Usage
-----
python debug_extraction.py --data-dir /path/to/l2a/ --samples duck_s2_transects.gpkg \
    [--band B04] [--date 2020-01-01] [-n 10]

Must sit next to extract_s2_transects.py.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol

from extraction import find_products

# ap = argparse.ArgumentParser()
# ap.add_argument("--data-dir", required=True)
# ap.add_argument("--samples", required=True)
# ap.add_argument("--layer", default="s2_transects")
# ap.add_argument("--band", default="B04")
# ap.add_argument("--date", default=None)
# ap.add_argument("-n", type=int, default=10)
# a = ap.parse_args()


f_gpkg = Path('/home/florent/Projects/GlobCoast/data_extract/s2_transects_duck.gpkg')
data_dir = '/home/florent/Projects/GlobCoast/eodag_data/s2/duck/'
buffer = 1
band = 'B04'
n = 40
date= None
g = gpd.read_file(f_gpkg, layer="s2_transects")
g = g[g[band].notna()]
# if a.date:
#     g = g[pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d") == a.date]
product = g["product"].value_counts().idxmax()
g = g[g["product"] == product]
path = find_products(data_dir)[product][band]

print(f"\nProduct : {product}\nFile    : {path}")
with rasterio.open(path) as src:
    print(f"Driver  : {src.driver}   CRS: {src.crs}   shape: {src.shape}   dtype: {src.dtypes[0]}   nodata: {src.nodata}")
    print(f"Transform: {src.transform}")
    print(f"Bounds  : {tuple(round(v, 1) for v in src.bounds)}")

    tf = Transformer.from_crs(4326, src.crs, always_xy=True)
    x, y = tf.transform(g.geometry.x.to_numpy(), g.geometry.y.to_numpy())
    ref = np.array([v[0] for v in src.sample(list(zip(x, y)))], dtype="float64")
    ref[ref == 0] = np.nan
    rows, cols = rowcol(src.transform, x, y)

g = g.assign(x=x, y=y, row=rows, col=cols, ref=ref)
diff = np.abs(g[band].to_numpy() - g["ref"].to_numpy())
print(f"\n{len(g)} points | max |gpkg - rasterio.sample| = {np.nanmax(diff):.3f} "
      f"| identical: {np.sum(diff == 0)}/{len(g)}")

print("\nPer-transect mean of", band)
print(pd.DataFrame({
    "lat_mean": g.groupby("transect_id").geometry.apply(lambda s: s.y.mean()),
    "gpkg": g.groupby("transect_id")[band].mean(),
    "rasterio": g.groupby("transect_id")["ref"].mean(),
}).sort_values("lat_mean").round(4).to_string())

print(f"\nFirst {n} points")
cols_show = ["transect_id", "dist_m", "x", "y", "row", "col", band, "ref"]
print(g[cols_show].head(n).round(2).to_string(index=False))
plt.plot(g['B04'][0:70])
plt.show()