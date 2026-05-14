import glob, re, os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as mgridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.stats import (norm as sp_norm, false_discovery_control,
                          linregress, wilcoxon, t as t_dist)
from scipy.ndimage import uniform_filter, gaussian_filter1d
import matplotlib.colors as mcolors
# ---- config ------------------------------------------------------------------
COMPOSITE_DIR   = "composites"
ALPHA           = 0.05
MIN_VALID_YEARS = 20
VLIM            = 0.3
SMOOTH_SIGMA    = 0
COMBINED_OUT    = "chlor_a_regional_trends.png"
GLOBAL_OUT      = "chlor_a_global_trend.png"
SLOPE_OUT       = "chlor_a_mk_slope.png"

# Latitudinal biome boundaries (absolute latitude, degrees)
BIOMES = {
    "Tropical":    ( 0,  15),
    "Subtropical": (15,  40),
    "Subpolar":    (40,  60),
    "Polar":       (60,  75),
}

NH_COLOURS = {
    "Tropical NH":    "#e63946",
    "Subtropical NH": "#f4a261",
    "Subpolar NH":    "#457b9d",
    "Polar NH":       "#1d3557",
}
SH_COLOURS = {
    "Tropical SH":    "#c77dff",
    "Subtropical SH": "#48cae4",
    "Subpolar SH":    "#52b788",
    "Polar SH":       "#1b4332",
}
GLOBAL_COLOUR = "#6c757d"
# ------------------------------------------------------------------------------


# ==============================================================================
# I/O
# ==============================================================================

def smooth_composite(arr, sigma):
    if sigma == 0:
        return arr
    size   = 2 * sigma + 1
    filled = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
    valid  = np.isfinite(arr).astype(np.float64)
    sum_vals  = uniform_filter(filled, size=size, mode="constant", cval=0.0)
    sum_valid = uniform_filter(valid,  size=size, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = np.where(sum_valid > 0, sum_vals / sum_valid, np.nan)
    return smoothed.astype(np.float32)


def load_composites(composite_dir, smooth_sigma):
    paths = sorted(glob.glob(os.path.join(composite_dir, "chlor_a_*.nc")))
    if not paths:
        raise FileNotFoundError(
            f"No composite files found in '{composite_dir}/'. "
            "Run chl_preprocess.py first.")
    years, grids, lats, lons = [], [], None, None
    for p in paths:
        m = re.search(r"chlor_a_(\d{4})\.nc", os.path.basename(p))
        if not m:
            continue
        yr = int(m.group(1))
        ds = xr.open_dataset(p)
        raw = ds["chlor_a"].values.astype(np.float32)
        if lats is None:
            lats = ds["lat"].values
            lons = ds["lon"].values
        ds.close()
        grids.append(smooth_composite(raw, smooth_sigma))
        years.append(yr)
        print(f"  {yr}: loaded  ({os.path.basename(p)})")
    stack = np.stack(grids, axis=0)
    return years, lats, lons, stack


# ==============================================================================
# Vectorised Mann-Kendall & Theil-Sen
# ==============================================================================

def mk_score_vectorised(X):
    n, m    = X.shape
    S       = np.zeros(m, dtype=np.int64)
    n_valid = np.sum(np.isfinite(X), axis=0).astype(np.int64)
    for lag in range(1, n):
        diff = X[lag:] - X[:n - lag]
        S   += np.nansum(np.sign(diff), axis=0).astype(np.int64)
    n_f   = n_valid.astype(np.float64)
    var_S = n_f * (n_f - 1.0) * (2.0 * n_f + 5.0) / 18.0
    var_S = np.maximum(var_S, 0.0)
    return S, var_S, n_valid


def mk_pvalue(S, var_S):
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(var_S > 0, (S - np.sign(S)) / np.sqrt(var_S), np.nan)
    p = 2.0 * sp_norm.sf(np.abs(Z))
    p[~np.isfinite(Z)] = np.nan
    return p.astype(np.float32)


def theilsen_vectorised(X, years, chunk_pixels=100_000):
    n, m   = X.shape
    yr     = np.array(years, dtype=np.float64)
    ii, jj = np.triu_indices(n, k=1)
    dy_yr  = yr[jj] - yr[ii]
    slope_out = np.full(m, np.nan, dtype=np.float32)
    for start in range(0, m, chunk_pixels):
        end   = min(start + chunk_pixels, m)
        Xc    = X[:, start:end]
        diffs = Xc[jj] - Xc[ii]
        with np.errstate(invalid="ignore"):
            slopes = diffs / dy_yr[:, None]
        slope_out[start:end] = np.nanmedian(slopes, axis=0).astype(np.float32)
        print(f"    Theil-Sen: {100*end/m:5.1f}%  ({end:,}/{m:,} pixels)", end="\r")
    print()
    return slope_out * 10.0   # per decade


# ==============================================================================
# Region time series helpers
# ==============================================================================

def _pixel_areas_km2(lats, lons):
    R_km    = 6371.0
    lat_rad = np.deg2rad(lats)
    dlat_r  = np.deg2rad(np.abs(np.mean(np.diff(lats))))
    dlon_r  = np.deg2rad(np.abs(np.mean(np.diff(lons))))
    area_1d = (R_km**2 * dlon_r
               * np.abs(np.sin(lat_rad + dlat_r / 2)
                        - np.sin(lat_rad - dlat_r / 2)))
    return np.broadcast_to(area_1d[:, None], (len(lats), len(lons))).copy()


def _compute_region_timeseries(stack, lats, lons, lat_mask_2d=None):
    area = _pixel_areas_km2(lats, lons)
    if lat_mask_2d is not None:
        area = np.where(lat_mask_2d, area, np.nan)
    n_years    = stack.shape[0]
    mean_log10 = np.full(n_years, np.nan)
    n_valid    = np.zeros(n_years, dtype=int)
    for i in range(n_years):
        chl   = stack[i].astype(np.float64)
        valid = np.isfinite(chl) & np.isfinite(area)
        n_valid[i] = int(valid.sum())
        if n_valid[i] == 0:
            continue
        a_v = area[valid]; c_v = chl[valid]
        mean_log10[i] = np.sum(c_v * a_v) / np.sum(a_v)
    return dict(mean_log10=mean_log10, n_valid=n_valid)


def _region_stats(years, vals):
    """
    Full trend statistics including:
      - OLS linear: slope, r, p
      - Mann-Kendall: p, direction
      - Trend classification: Increasing / Decreasing / No trend
      - Quadratic acceleration test: a_quad coefficient + p_quad
      - Smoothed and fitted curves
    """
    yrs  = np.array(years, dtype=float)
    vals = np.array(vals,  dtype=float)
    finite = np.isfinite(vals)
    yrs_f  = yrs[finite]
    vals_f = vals[finite]
    n      = len(vals_f)

    # OLS linear
    slope, intercept, r, p_ols, _ = linregress(yrs_f, vals_f)

    # Mann-Kendall
    S = 0
    for lag in range(1, n):
        S += np.sum(np.sign(vals_f[lag:] - vals_f[:n - lag]))
    n_f   = float(n)
    var_S = n_f * (n_f - 1) * (2 * n_f + 5) / 18.0
    Z     = (S - np.sign(S)) / np.sqrt(var_S)
    mk_p  = float(2.0 * sp_norm.sf(abs(Z)))

    # Trend classification
    if mk_p < ALPHA and slope > 0:
        classification = "Increasing"
    elif mk_p < ALPHA and slope < 0:
        classification = "Decreasing"
    else:
        classification = "No trend"

    # Quadratic fit (acceleration)
    a_quad = b_quad = c_quad = p_quad = r2_quad = np.nan
    try:
        t_c  = yrs_f - yrs_f.mean()
        A_q  = np.column_stack([t_c**2, t_c, np.ones_like(t_c)])
        coeffs_q, _, _, _ = np.linalg.lstsq(A_q, vals_f, rcond=None)
        a_quad, b_quad, c_quad = coeffs_q
        res   = vals_f - (a_quad * t_c**2 + b_quad * t_c + c_quad)
        ss_res = np.sum(res**2)
        ss_tot = np.sum((vals_f - vals_f.mean())**2)
        r2_quad = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        if ss_res > 0 and n > 3:
            mse  = ss_res / (n - 3)
            ATA  = A_q.T @ A_q
            se_a = np.sqrt(mse * np.linalg.inv(ATA)[0, 0])
            t_a  = a_quad / se_a
            p_quad = float(2 * t_dist.sf(abs(t_a), df=n - 3))
    except Exception:
        pass

    # Acceleration classification
    if np.isfinite(p_quad) and p_quad < ALPHA:
        accel_class = "Accelerating" if a_quad > 0 else "Decelerating"
    else:
        accel_class = "Constant rate"

    smoothed  = gaussian_filter1d(vals, sigma=2.0)
    fit_line  = slope * yrs + intercept
    if np.isfinite(a_quad):
        t_all     = yrs - yrs.mean()
        quad_line = a_quad * t_all**2 + b_quad * t_all + c_quad
    else:
        quad_line = None

    return dict(
        slope=slope, intercept=intercept, r=r, p_ols=p_ols,
        mk_p=mk_p, mk_direction=float(np.sign(S)),
        classification=classification,
        a_quad=a_quad, p_quad=p_quad, r2_quad=r2_quad,
        accel_class=accel_class,
        smoothed=smoothed, fit_line=fit_line, quad_line=quad_line,
    )


def _fmt_p(p):
    if not np.isfinite(p) or p <= 0:
        return "< 1e-15"
    if p >= 0.001:
        return f"{p:.4f}"
    exp  = int(np.floor(np.log10(p)))
    mant = p / 10 ** exp
    return f"{mant:.2f}e{exp}"


def _sig_stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def _trend_arrow(classification):
    return {"Increasing": "up greening",
            "Decreasing": "down browning",
            "No trend":   "-> stable"}.get(classification, "?")


# ==============================================================================
# Build region dictionary
# ==============================================================================

def build_regions(stack, lats, lons, years):
    lat2d   = np.broadcast_to(lats[:, None], (len(lats), len(lons)))
    regions = {}

    # Global
    ts    = _compute_region_timeseries(stack, lats, lons)
    stats = _region_stats(years, ts["mean_log10"])
    regions["Global"] = dict(ts=ts, stats=stats, colour=GLOBAL_COLOUR, mask=None)

    # NH biomes (positive latitudes)
    for bname, (blo, bhi) in BIOMES.items():
        label = f"{bname} NH"
        mask  = (lat2d >= blo) & (lat2d < bhi)
        ts    = _compute_region_timeseries(stack, lats, lons, mask)
        stats = _region_stats(years, ts["mean_log10"])
        regions[label] = dict(ts=ts, stats=stats,
                              colour=NH_COLOURS[label], mask=mask)

    # SH biomes (negative latitudes)
    for bname, (blo, bhi) in BIOMES.items():
        label = f"{bname} SH"
        mask  = (lat2d <= -blo) & (lat2d > -bhi)
        ts    = _compute_region_timeseries(stack, lats, lons, mask)
        stats = _region_stats(years, ts["mean_log10"])
        regions[label] = dict(ts=ts, stats=stats,
                              colour=SH_COLOURS[label], mask=mask)

    return regions


# ==============================================================================
# Map plots
# ==============================================================================

def _base_ax(fig, pos=111):
    ax = fig.add_subplot(pos, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.LAND,      facecolor="#c8b89a", zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4,       zorder=3)
    ax.gridlines(linewidth=0.3, color="white", alpha=0.4, linestyle="--")
    return ax


def plot_slope(lons, lats, slope, year_range, vlim, path):
    fig = plt.figure(figsize=(16, 8), dpi=150)
    ax  = _base_ax(fig)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)

    # Define colors: Bright Blue, White/Light Yellow, Bright Green
    #colors = ["#2655f0", "#FFFFE0", "#4b8c1f"]  # Blue -> LightYellow -> Green
    colors = [
        (0.0, '#1a365d'),  # Deep Ocean Blue
        (0.4, '#a3c2f0'),  # Soft Sky Blue
        (0.5, '#f7f9fa'),  # Clean Neutral Center
        (0.6, '#a2e0a6'),  # Soft Mint Green
        (1.0, '#1b5e20')   # Deep Earth Green
    ]
    cmap_name = "blue_green_div"

    # Create the custom colormap
    custom_cmap = mcolors.LinearSegmentedColormap.from_list(cmap_name, colors)
    im = ax.pcolormesh(lons, lats, slope, transform=ccrs.PlateCarree(),
                       cmap=custom_cmap, norm=norm, rasterized=True, shading="auto")
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                        pad=0.04, fraction=0.04, extend="both")
    cbar.set_label("Theil-Sen slope  [delta log10(Chl-a) per decade]", fontsize=11)
    ax.set_title(f"MODIS-Aqua Chl-a -- Theil-Sen Trend Slope\n{year_range}",
                 fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Slope map -> {path}")


def plot_statsig(lons, lats, slope, sig, year_range, vlim, alpha, path):
    fig = plt.figure(figsize=(16, 8), dpi=150)
    ax  = _base_ax(fig)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)
    ax.pcolormesh(lons, lats, slope, transform=ccrs.PlateCarree(),
                  cmap="RdBu_r", norm=norm, alpha=0.15,
                  rasterized=True, shading="auto")
    im = ax.pcolormesh(lons, lats, np.where(sig, slope, np.nan),
                       transform=ccrs.PlateCarree(),
                       cmap="RdBu_r", norm=norm, alpha=1.0,
                       rasterized=True, shading="auto")
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                        pad=0.04, fraction=0.04, extend="both")
    cbar.set_label(
        f"Theil-Sen slope [delta log10(Chl-a) per decade] | BH-FDR q<{alpha}",
        fontsize=11)
    n_sig   = int(sig.sum())
    n_ocean = int(np.isfinite(slope).sum())
    ax.text(0.01, 0.02,
            f"Significant pixels (BH-FDR q<{alpha}): {n_sig:,}/{n_ocean:,} "
            f"({100*n_sig/n_ocean:.1f}%)",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=3))
    ax.set_title(
        f"MODIS-Aqua Chl-a -- Significant Trends (BH-FDR q<{alpha})\n{year_range}",
        fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Significance map -> {path}")


# ==============================================================================
# Figure 1: Global time series + hemisphere biome bars
# ==============================================================================

def plot_global_figure(regions, years, path):
    yrs        = np.array(years, dtype=float)
    biome_order = list(BIOMES.keys())
    n_biomes    = len(biome_order)

    fig = plt.figure(figsize=(20, 18), dpi=150)
    gs_outer = mgridspec.GridSpec(3, 1, figure=fig,
                                  height_ratios=[2.2, 1.6, 1.6],
                                  hspace=0.55,
                                  top=0.93, bottom=0.06,
                                  left=0.07, right=0.97)

    # ---- A. Global time series -----------------------------------------------
    ax_g  = fig.add_subplot(gs_outer[0])
    ax_gn = ax_g.twinx()

    grd  = regions["Global"]
    gts  = grd["ts"]
    gst  = grd["stats"]
    vals = gts["mean_log10"]
    npix = gts["n_valid"]

    ax_gn.bar(yrs, npix / 1e3, width=0.6, color="0.80", alpha=0.4, zorder=1)
    ax_gn.set_ylabel("Valid pixels (x10^3)", fontsize=8, color="0.55")
    ax_gn.tick_params(axis="y", labelsize=7.5, colors="0.55")
    ax_gn.set_ylim(0, npix.max() / 1e3 * 3.5)

    ax_g.scatter(yrs, vals, color=GLOBAL_COLOUR, s=44, zorder=5,
                 edgecolors="white", linewidths=0.6)
    ax_g.plot(yrs, vals, color=GLOBAL_COLOUR, lw=0.7, alpha=0.35, zorder=3)
    ax_g.plot(yrs, gst["smoothed"], color=GLOBAL_COLOUR, lw=2.8, zorder=4,
              label="Gaussian smoothed (sigma=2 yr)")
    ax_g.plot(yrs, gst["fit_line"], color="#222222", lw=1.8, ls="--", zorder=6,
              label="OLS linear trend")
    if gst["quad_line"] is not None:
        ax_g.plot(yrs, gst["quad_line"], color="#e07b00", lw=1.8,
                  ls=":", zorder=6, label="Quadratic fit")

    cls     = gst["classification"]
    cls_col = {"Increasing": "#2ca02c", "Decreasing": "#d62728",
               "No trend": "#888888"}[cls]
    ax_g.text(0.01, 0.98,
              f"Global Ocean\n"
              f"OLS  r={gst['r']:+.3f},  p={_fmt_p(gst['p_ols'])} {_sig_stars(gst['p_ols'])}\n"
              f"Mann-Kendall  p={_fmt_p(gst['mk_p'])} {_sig_stars(gst['mk_p'])}\n"
              f"Trend: {_trend_arrow(cls)}\n"
              f"Acceleration: {gst['accel_class']}  (p={_fmt_p(gst['p_quad'])})",
              transform=ax_g.transAxes, fontsize=9, va="top", family="monospace",
              bbox=dict(facecolor="white", edgecolor=cls_col,
                        linewidth=1.5, boxstyle="round,pad=0.4", alpha=0.93),
              zorder=7)

    ax_g.set_xlim(yrs[0] - 0.5, yrs[-1] + 0.5)
    ax_g.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax_g.tick_params(labelsize=9)
    ax_g.set_xlabel("Year", fontsize=10)
    ax_g.set_ylabel("Global mean log10(Chl-a)  [log10 mg m^-3]", fontsize=10)
    ax_g.set_title("Global Ocean Chlorophyll-a Trend  (MODIS-Aqua)",
                   fontsize=13, fontweight="bold", color=GLOBAL_COLOUR)
    ax_g.grid(axis="y", lw=0.35, color="0.88")
    ax_g.grid(axis="x", lw=0.35, ls=":", color="0.88")
    ax_g.legend(fontsize=8.5, loc="lower right", framealpha=0.85)
    ax_g.set_zorder(ax_gn.get_zorder() + 1)
    ax_g.patch.set_visible(False)

    # ---- B. Biome slope bar chart -------------------------------------------
    ax_b = fig.add_subplot(gs_outer[1])

    x_nh  = np.arange(n_biomes, dtype=float)
    x_sh  = x_nh + n_biomes + 1.5
    bar_w = 0.55

    cls_edge = {"Increasing": "#2ca02c", "Decreasing": "#d62728",
                "No trend": "#888888"}

    for i, bname in enumerate(biome_order):
        for x_pos, hem in [(x_nh[i], "NH"), (x_sh[i], "SH")]:
            label = f"{bname} {hem}"
            rd    = regions.get(label)
            if rd is None:
                continue
            st        = rd["stats"]
            col       = rd["colour"]
            slope_val = st["slope"] * 10
            edge_col  = cls_edge[st["classification"]]
            alpha_bar = 1.0 if st["mk_p"] < ALPHA else 0.35
            ax_b.bar(x_pos, slope_val, width=bar_w,
                     color=col, alpha=alpha_bar,
                     edgecolor=edge_col, linewidth=2.0, zorder=3)
            stars = _sig_stars(st["mk_p"])
            if stars != "n.s.":
                offset = abs(slope_val) * 0.12 + 0.0001
                y_txt  = slope_val + (offset if slope_val >= 0 else -offset)
                ax_b.text(x_pos, y_txt, stars, ha="center",
                          va="bottom" if slope_val >= 0 else "top",
                          fontsize=9, fontweight="bold", color=edge_col)

    ax_b.axhline(0, color="0.4", lw=1.0, ls="--")
    ax_b.axhspan(0,   0.002, color="#2ca02c", alpha=0.05)
    ax_b.axhspan(-0.002, 0,  color="#d62728", alpha=0.05)

    mid_nh = x_nh.mean(); mid_sh = x_sh.mean()
    ylim_b = ax_b.get_ylim()
    y_label_pos = ylim_b[1] - (ylim_b[1] - ylim_b[0]) * 0.08
    ax_b.text(mid_nh, y_label_pos, "Northern Hemisphere",
              ha="center", fontsize=11, fontweight="bold", color="#1d3557")
    ax_b.text(mid_sh, y_label_pos, "Southern Hemisphere",
              ha="center", fontsize=11, fontweight="bold", color="#1b4332")

    tick_x = np.concatenate([x_nh, x_sh])
    tick_l = biome_order + biome_order
    ax_b.set_xticks(tick_x)
    ax_b.set_xticklabels(tick_l, fontsize=10)
    ax_b.set_ylabel("OLS slope  [log10(Chl-a) per decade]", fontsize=10)
    ax_b.set_title("Biome OLS Slope by Hemisphere  "
                   "(opaque = MK p<0.05 | border = trend direction)",
                   fontsize=11)
    ax_b.grid(axis="y", lw=0.35, color="0.88")

    legend_els = [
        Patch(facecolor="white", edgecolor="#2ca02c", lw=2, label="Increasing (sig.)"),
        Patch(facecolor="white", edgecolor="#d62728", lw=2, label="Decreasing (sig.)"),
        Patch(facecolor="white", edgecolor="#888888", lw=2, label="No significant trend"),
        Patch(facecolor="grey",  alpha=0.35, label="Not significant (MK p>=0.05)"),
    ]
    ax_b.legend(handles=legend_els, fontsize=8.5, loc="lower right", framealpha=0.85)

    # ---- C. Acceleration bar chart -------------------------------------------
    ax_a = fig.add_subplot(gs_outer[2])

    for i, bname in enumerate(biome_order):
        for x_pos, hem in [(x_nh[i], "NH"), (x_sh[i], "SH")]:
            label = f"{bname} {hem}"
            rd    = regions.get(label)
            if rd is None:
                continue
            st    = rd["stats"]
            col   = rd["colour"]
            a_val = st["a_quad"]
            if not np.isfinite(a_val):
                continue
            sig_accel = np.isfinite(st["p_quad"]) and st["p_quad"] < ALPHA
            edge_col  = "#6a0dad" if a_val > 0 else "#ff7f0e"
            alpha_bar = 1.0 if sig_accel else 0.35
            ax_a.bar(x_pos, a_val * 1e4, width=bar_w,
                     color=col, alpha=alpha_bar,
                     edgecolor=edge_col, linewidth=2.0, zorder=3)
            if sig_accel:
                offset = abs(a_val * 1e4) * 0.12 + 0.00002
                y_txt  = a_val * 1e4 + (offset if a_val >= 0 else -offset)
                ax_a.text(x_pos, y_txt, _sig_stars(st["p_quad"]),
                          ha="center",
                          va="bottom" if a_val >= 0 else "top",
                          fontsize=9, fontweight="bold", color=edge_col)

    ax_a.axhline(0, color="0.4", lw=1.0, ls="--")
    ylim_a = ax_a.get_ylim()
    if ylim_a[1] > 0:
        ax_a.axhspan(0, ylim_a[1], color="#6a0dad", alpha=0.04)
    if ylim_a[0] < 0:
        ax_a.axhspan(ylim_a[0], 0, color="#ff7f0e", alpha=0.04)

    y_label_a = ax_a.get_ylim()[1] - (ax_a.get_ylim()[1] - ax_a.get_ylim()[0]) * 0.08
    ax_a.text(mid_nh, y_label_a, "Northern Hemisphere",
              ha="center", fontsize=11, fontweight="bold", color="#1d3557")
    ax_a.text(mid_sh, y_label_a, "Southern Hemisphere",
              ha="center", fontsize=11, fontweight="bold", color="#1b4332")

    ax_a.set_xticks(tick_x)
    ax_a.set_xticklabels(tick_l, fontsize=10)
    ax_a.set_ylabel("Quadratic coeff x10^4  [log10(Chl-a) yr^-2]", fontsize=10)
    ax_a.set_title(
        "Rate-of-Change Acceleration  (quadratic fit coefficient)\n"
        "Positive = trend accelerating over time | Negative = decelerating | opaque = p<0.05",
        fontsize=11)
    ax_a.grid(axis="y", lw=0.35, color="0.88")

    acc_els = [
        Patch(facecolor="white", edgecolor="#6a0dad", lw=2, label="Accelerating (p<0.05)"),
        Patch(facecolor="white", edgecolor="#ff7f0e", lw=2, label="Decelerating (p<0.05)"),
        Patch(facecolor="grey",  alpha=0.35,  label="Not significant"),
    ]
    ax_a.legend(handles=acc_els, fontsize=8.5, loc="lower right", framealpha=0.85)

    fig.suptitle(
        f"MODIS-Aqua  --  Global & Regional Ocean Chlorophyll-a  ({years[0]}-{years[-1]})\n"
        "A: Global time series  |  B: Biome OLS slope by hemisphere  |  "
        "C: Acceleration (quadratic coefficient)",
        fontsize=11, y=0.975)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Global figure -> {path}")


# ==============================================================================
# Figure 2: 4 biomes x 2 hemispheres time series
# ==============================================================================

def plot_regional_grid(regions, years, slope_map, lats, lons, path):
    yrs         = np.array(years, dtype=float)
    lat2d       = np.broadcast_to(lats[:, None], (len(lats), len(lons)))
    biome_order = list(BIOMES.keys())
    n_biomes    = len(biome_order)

    fig = plt.figure(figsize=(16, 16), dpi=150)
    # 2 rows: NH ts | SH ts
    gs = mgridspec.GridSpec(2, n_biomes,
                            height_ratios=[2.5, 2.5],
                            hspace=0.40, wspace=0.40,
                            top=0.93, bottom=0.05,
                            left=0.07, right=0.97)

    def _draw_ts(ax_t, yrs, vals, n_pix, st, col, label):
        ax_n = ax_t.twinx()
        ax_n.bar(yrs, n_pix / 1e3, width=0.6, color="0.80", alpha=0.40, zorder=1)
        ax_n.set_ylabel("Valid px (x10^3)", fontsize=6.5, color="0.55")
        ax_n.tick_params(axis="y", labelsize=6, colors="0.55")
        ax_n.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax_n.set_ylim(0, max(n_pix.max(), 1) / 1e3 * 3.5)

        ax_t.scatter(yrs, vals, color=col, s=30, zorder=4,
                     edgecolors="white", linewidths=0.4)
        ax_t.plot(yrs, vals, color=col, lw=0.7, alpha=0.35, zorder=3)
        ax_t.plot(yrs, st["smoothed"], color=col, lw=2.6, zorder=5,
                  label="Smoothed")
        ax_t.plot(yrs, st["fit_line"], color="#222222", lw=1.6, ls="--", zorder=6,
                  label="OLS")
        if st["quad_line"] is not None:
            ax_t.plot(yrs, st["quad_line"], color="#e07b00", lw=1.3,
                      ls=":", zorder=6, label="Quad")

        cls     = st["classification"]
        cls_col = {"Increasing": "#2ca02c", "Decreasing": "#d62728",
                   "No trend": "#888888"}[cls]
        ann = (
            f"OLS r={st['r']:+.3f}, p={_fmt_p(st['p_ols'])} {_sig_stars(st['p_ols'])}\n"
            f"MK p={_fmt_p(st['mk_p'])} {_sig_stars(st['mk_p'])}\n"
            f"{_trend_arrow(cls)}\n"
            f"Accel: {st['accel_class']}"
        )
        ax_t.text(0.03, 0.97, ann, transform=ax_t.transAxes,
                  fontsize=6.5, va="top", family="monospace",
                  bbox=dict(facecolor="white", edgecolor=cls_col,
                            linewidth=1.2, boxstyle="round,pad=0.3", alpha=0.92),
                  zorder=7)

        ax_t.set_xlim(yrs[0] - 0.5, yrs[-1] + 0.5)
        ax_t.xaxis.set_major_locator(plt.MultipleLocator(4))
        ax_t.tick_params(labelsize=7.5)
        ax_t.set_xlabel("Year", fontsize=8)
        ax_t.set_ylabel("Mean log10(Chl-a)", fontsize=8)
        ax_t.set_title(label, fontsize=10, pad=6, color=col, fontweight="bold")
        ax_t.grid(axis="y", lw=0.35, color="0.88")
        ax_t.grid(axis="x", lw=0.35, ls=":", color="0.88")
        ax_t.set_zorder(ax_n.get_zorder() + 1)
        ax_t.patch.set_visible(False)

    for col_i, bname in enumerate(biome_order):
        for row_off, hem in enumerate(["NH", "SH"]):
            label = f"{bname} {hem}"
            rd    = regions[label]
            ts    = rd["ts"]
            st    = rd["stats"]
            col   = rd["colour"]
            vals  = ts["mean_log10"]
            npix  = ts["n_valid"]

            # Time series row
            ax_ts = fig.add_subplot(gs[row_off, col_i])
            _draw_ts(ax_ts, yrs, vals, npix, st, col, label)


    # Row labels
    fig.text(0.02, 0.84, "NH time series", va="center",
             fontsize=11, fontweight="bold", color="#1d3557", rotation=90)
    fig.text(0.02, 0.61, "SH time series", va="center",
             fontsize=11, fontweight="bold", color="#1b4332", rotation=90)
    fig.text(0.02, 0.35, "NH pixel slopes", va="center",
             fontsize=10, color="#1d3557", rotation=90)
    fig.text(0.02, 0.14, "SH pixel slopes", va="center",
             fontsize=10, color="#1b4332", rotation=90)

    fig.suptitle(
        f"MODIS-Aqua  --  Regional Ocean Chl-a by Hemisphere & Biome  "
        f"({years[0]}-{years[-1]})\n"
        "Rows 1-2: time series (dashed=OLS, dotted=quadratic)  |  "
        "Rows 3-4: pixel-slope distributions (Wilcoxon vs zero)\n"
        "Border colour: green=Increasing, red=Decreasing, grey=No trend",
        fontsize=10.5, y=0.975)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Regional grid figure -> {path}")


# ==============================================================================
# Summary table
# ==============================================================================

def print_summary(regions, years):
    hdr = (f"{'Region':<22} {'Class':>12} {'Accel':>16} "
           f"{'Slope/dec':>12} {'MK p':>10} {'Quad p':>10}")
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("=" * len(hdr))
    order = ["Global"] + \
            [f"{b} NH" for b in BIOMES] + \
            [f"{b} SH" for b in BIOMES]
    for label in order:
        if label not in regions:
            continue
        st = regions[label]["stats"]
        slope_dec = st["slope"] * 10
        p_q = st["p_quad"] if np.isfinite(st["p_quad"]) else float("nan")
        print(f"{label:<22} {st['classification']:>12} {st['accel_class']:>16} "
              f"{slope_dec:>+12.5f} {st['mk_p']:>10.4f} {p_q:>10.4f}")
    print("=" * len(hdr) + "\n")


# ==============================================================================
# Main
# ==============================================================================

def main():
    print(f"Loading annual composites from ./{COMPOSITE_DIR}/ ...")
    years, lats, lons, stack = load_composites(COMPOSITE_DIR, SMOOTH_SIGMA)
    nlat, nlon = len(lats), len(lons)
    n_years    = len(years)
    year_range = f"{years[0]}-{years[-1]}"
    print(f"\n{n_years} years | grid {nlat}x{nlon} = {nlat*nlon:,} pixels")

    # Pixel-wise MK + Theil-Sen
    X = stack.reshape(n_years, -1).astype(np.float64)
    n_valid = np.sum(np.isfinite(X), axis=0)
    sparse  = n_valid < MIN_VALID_YEARS
    X[:, sparse] = np.nan

    print("\nComputing MK S statistic ...")
    S, var_S, _ = mk_score_vectorised(X)
    p_flat      = mk_pvalue(S, var_S)
    p_flat[sparse] = np.nan

    print("Computing Theil-Sen slopes ...")
    slope_flat = theilsen_vectorised(X, years)
    slope_flat[sparse] = np.nan

    slope = slope_flat.reshape(nlat, nlon)

    # Map outputs
    plot_slope(lons, lats, slope, year_range, VLIM, SLOPE_OUT)

    # Region time series
    print("\nBuilding regional time series ...")
    regions = build_regions(stack, lats, lons, years)

    # Summary table
    print_summary(regions, years)

    # Figures
    print("\nGenerating global summary figure ...")
    plot_global_figure(regions, years, GLOBAL_OUT)

    print("Generating hemisphere x biome grid figure ...")
    plot_regional_grid(regions, years, slope, lats, lons, COMBINED_OUT)

    print("\nDone.")


if __name__ == "__main__":
    main()
