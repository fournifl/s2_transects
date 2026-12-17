#!/usr/bin/env python
"""Visual check of extract_s2_transects.py output with Bokeh.

Shows the true-colour image (B04/B03/B02) of ONE acquisition, and the RGB values
extracted at the transect points. Click on the legend labels to toggle layers:
    - "Sentinel-2 RGB"        the image
    - "Transects"             the transect lines
    - "Extracted RGB"         one dot per sample point, filled with its extracted RGB
                              (hidden at start; hover for transect_id, dist_m, band values)
    - "Extracted <band>"      same dots coloured by the value of ONE band (viridis, 2-98 %
                              percentile range given in the label; SCL uses class colours),
                              one legend entry per band, hidden at start

If the extraction is right, each dot should blend into the image underneath it
(toggle the layer on and off to compare).

Usage
-----
python plot_s2_transects.py \
    --data-dir /path/to/eodag_data/investigation/duck/l2a/ \
    --samples duck_s2_transects.gpkg \
    --out check.html [--date 2020-01-01] [--buffer 500] [--bands B08,B11,SCL]

Must sit in the same folder as extract_s2_transects.py (it reuses its product finder).
Dependencies: bokeh geopandas pyogrio rasterio pyproj pandas numpy
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper
from bokeh.palettes import Viridis256
from bokeh.plotting import figure, output_file, save
from bokeh.transform import linear_cmap
from pyproj import Transformer
from rasterio.windows import Window, from_bounds

from extraction import PRODUCT_RE, find_products

VMAX = 0.3   # reflectance mapped to white
GAMMA = 1.8  # display gamma (same for image and dots)
BAND_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A",
              "B09", "B11", "B12", "SCL", "AOT", "WVP"]
# SCL classes 0..11 (no data, saturated, dark, cloud shadow, vegetation, not vegetated,
# water, unclassified, cloud medium, cloud high, thin cirrus, snow)
SCL_PALETTE = ["#000000", "#ff0000", "#2f2f2f", "#643200", "#00a000", "#ffe65a",
               "#0000ff", "#808080", "#c0c0c0", "#ffffff", "#64c8ff", "#ff96ff"]


def to_reflectance(arr, baseline):
    offset = 1000.0 if baseline >= 400 else 0.0
    return (arr.astype("float32") - offset) / 10000.0


def stretch(refl):
    """reflectance -> 0..255 uint8 (NaN -> 0)."""
    v = np.clip(np.nan_to_num(refl, nan=0.0) / VMAX, 0, 1) ** (1 / GAMMA)
    return (v * 255).astype("uint8")


def read_rgb_window(band_paths, bounds, baseline, max_px=2500):
    """Read B04/B03/B02 over `bounds` (in raster CRS). Returns rgb uint8, alpha, extent, crs."""
    chans, alpha = [], None
    with rasterio.open(band_paths["B04"]) as ref:
        crs = ref.crs
        win = from_bounds(*bounds, transform=ref.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, ref.width, ref.height))
        t = ref.window_transform(win)
        w_full, h_full = int(win.width), int(win.height)
    scale = min(1.0, max_px / max(w_full, h_full))
    out_shape = (max(int(h_full * scale), 1), max(int(w_full * scale), 1))

    for band in ("B04", "B03", "B02"):
        with rasterio.open(band_paths[band]) as src:
            arr = src.read(1, window=win, out_shape=out_shape)
        valid = arr != 0
        alpha = valid if alpha is None else (alpha & valid)
        chans.append(stretch(to_reflectance(arr, baseline)))

    rgb = np.dstack(chans)
    extent = dict(x=t.c, y=t.f + h_full * t.e, dw=w_full * t.a, dh=h_full * abs(t.e))
    return rgb, alpha, extent, crs


def rgba_for_bokeh(rgb, alpha):
    h, w, _ = rgb.shape
    img = np.empty((h, w), dtype=np.uint32)
    view = img.view(dtype=np.uint8).reshape(h, w, 4)
    view[..., :3] = np.flipud(rgb)           # bokeh origin is bottom-left
    view[..., 3] = np.flipud(alpha) * 255
    return img


def main():
    # ap = argparse.ArgumentParser()
    # ap.add_argument("--data-dir", required=True)
    # ap.add_argument("--samples", required=True, help="gpkg written by extract_s2_transects.py")
    # ap.add_argument("--layer", default="s2_transects")
    # ap.add_argument("--out", default="check_transects.html")
    # ap.add_argument("--date", default=None, help="YYYY-MM-DD (default: acquisition with most valid points)")
    # ap.add_argument("--buffer", type=float, default=500.0, help="margin around the transects (m)")
    # ap.add_argument("--bands", default=None,
    #                 help="comma-separated bands to add as toggleable layers (default: all in the file)")
    # args = ap.parse_args()

    f_gpkg = Path('/home/florent/Projects/GlobCoast/data_extract/s2_transects_duck.gpkg')
    data_dir = '/home/florent/Projects/GlobCoast/eodag_data/s2/duck/'
    buffer = 1
    date = None
    bands = None
    html_out = '/home/florent/Projects/GlobCoast/data_extract/s2_transects_duck.html'
    g = gpd.read_file(f_gpkg)
    # g = gpd.read_file(args.samples, layer=args.layer)
    g["date"] = g["date"].astype("datetime64[ns]")
    for b in ("B02", "B03", "B04"):
        if b not in g.columns:
            raise SystemExit(f"Column {b} missing in {f_gpkg}")

    # ---- pick the acquisition ------------------------------------------------
    ok = g[["B02", "B03", "B04"]].notna().all(axis=1)
    if date:
        cand = g[ok & (g["date"].dt.strftime("%Y-%m-%d") == date)]
        if cand.empty:
            raise SystemExit(f"No valid points for {date}. Available dates e.g.: "
                             f"{sorted(g['date'].dt.strftime('%Y-%m-%d').unique())[:10]}")
        product = cand["product"].value_counts().idxmax()
    else:
        product = g[ok]["product"].value_counts().idxmax()
    s = g[ok & (g["product"] == product)].copy()
    print(f"Product: {product}  ({len(s)} valid points)")

    products = find_products(data_dir)
    if product not in products:
        raise SystemExit(f"{product} not found under {data_dir}")
    paths = products[product]
    baseline = int(PRODUCT_RE.search(product).group(3))

    # ---- image window in raster CRS ------------------------------------------
    with rasterio.open(paths["B04"]) as src:
        crs = src.crs
    tf = Transformer.from_crs(4326, crs, always_xy=True)
    s["x"], s["y"] = tf.transform(s.geometry.x.to_numpy(), s.geometry.y.to_numpy())
    bounds = (s.x.min() - buffer, s.y.min() - buffer,
              s.x.max() + buffer, s.y.max() + buffer)
    rgb, alpha, ext, _ = read_rgb_window(paths, bounds, baseline)

    # ---- extracted values -> display colours ---------------------------------
    already_refl = np.nanmax(s["B04"].to_numpy()) < 5  # extraction run with --reflectance
    cols = []
    for b in ("B04", "B03", "B02"):
        v = s[b].to_numpy().astype("float32")
        cols.append(stretch(v if already_refl else to_reflectance(v, baseline)))
    s["color"] = ["#%02x%02x%02x" % tuple(c) for c in zip(*cols)]

    # ---- bokeh ---------------------------------------------------------------
    height = int(900 * ext["dh"] / ext["dw"])
    p = figure(width=900, height=max(height, 300), match_aspect=True,
               tools="pan,wheel_zoom,box_zoom,reset,save",
               title=f"{product} - click legend labels to toggle layers",
               x_axis_label=f"x ({crs.to_string()})", y_axis_label="y")
    p.x_range.range_padding = p.y_range.range_padding = 0

    p.image_rgba(image=[rgba_for_bokeh(rgb, alpha)], x=ext["x"], y=ext["y"],
                 dw=ext["dw"], dh=ext["dh"], legend_label="Sentinel-2 RGB")

    s = s.sort_values(["transect_id", "dist_m"])
    xs = [grp.x.tolist() for _, grp in s.groupby("transect_id")]
    ys = [grp.y.tolist() for _, grp in s.groupby("transect_id")]
    p.multi_line(xs, ys, line_color="yellow", line_width=1.5, legend_label="Transects")

    # one shared source: RGB colours + every band column (used by hover and band layers)
    all_bands = [b for b in BAND_ORDER if b in s.columns]
    band_layers = all_bands
    if bands:
        wanted = [b.strip() for b in bands.split(",")]
        band_layers = [b for b in all_bands if b in wanted]
    data = dict(x=s.x, y=s.y, color=s.color,
                transect_id=s.transect_id.astype(str), dist_m=s.dist_m)
    for b in all_bands:
        data[b] = s[b]
    src_pts = ColumnDataSource(data)

    renderers = []
    pts = p.scatter("x", "y", source=src_pts, size=9, fill_color="color",
                    line_color="black", line_width=1, legend_label="Extracted RGB")
    pts.visible = False  # click the legend label to show
    renderers.append(pts)

    for b in band_layers:
        v = s[b].to_numpy(dtype="float64")
        if b == "SCL":
            fill = {"field": "SCL", "transform": LinearColorMapper(
                palette=SCL_PALETTE, low=0, high=11, nan_color="gray")}
            label = "Extracted SCL (classes)"
        else:
            if not np.isfinite(v).any():
                continue
            lo, hi = np.nanpercentile(v, [2, 98])
            if lo == hi:
                lo, hi = np.nanmin(v), np.nanmax(v) + 1e-9
            fill = linear_cmap(b, Viridis256, lo, hi, nan_color="gray")
            label = f"Extracted {b} ({lo:.3g} - {hi:.3g})"
        r = p.scatter("x", "y", source=src_pts, size=9, fill_color=fill,
                      line_color="black", line_width=1, legend_label=label)
        r.visible = False
        renderers.append(r)

    tooltips = [("transect", "@transect_id"), ("dist (m)", "@dist_m")]
    tooltips += [(b, f"@{b}") for b in all_bands]
    p.add_tools(HoverTool(renderers=renderers, tooltips=tooltips))

    p.legend.click_policy = "hide"
    p.legend.label_text_font_size = "9pt"
    p.add_layout(p.legend[0], "right")

    output_file(html_out, title="Transect extraction check")
    save(column(p))
    print(f"Saved {html_out}")


if __name__ == "__main__":
    main()
