"""
Step 1 of 2: Preprocess MODIS-Aqua daily chlorophyll-a files into annual
composites saved as compact NetCDF files.

Run this once (or re-run when you add new years).  Each output file is a
single float32 grid (~35 MB at 9 km resolution) rather than 63+ daily files
(~4 GB loaded simultaneously).  The trend analysis script loads only these
small composites, so it never needs to touch the raw daily files again.

Expected input pattern:
    AQUA_MODIS.YYYYMMDD.L3m.DAY.CHL.chlor_a.9km.nc

Output:
    composites/chlor_a_YYYY.nc    — one file per year

Usage:
    python chl_preprocess.py
    python chl_preprocess.py --years 2023 2024   # reprocess specific years only
    python chl_preprocess.py --skip-existing      # skip years already on disk
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import xarray as xr

# ── config ────────────────────────────────────────────────────────────────────
FILE_PATTERN  = "AQUA_MODIS.*.L3m.DAY.CHL.chlor_a.9km.nc"
OUT_DIR       = "composites"
LOG_TRANSFORM = True    # apply log10 before averaging — keep consistent with
                        # whatever the trend script expects
# ─────────────────────────────────────────────────────────────────────────────


def year_from_path(path):
    m = re.search(r"\.(\d{4})\d{4}\.", path)
    if not m:
        raise ValueError(f"Cannot parse year from: {path}")
    return int(m.group(1))


def composite_path(year):
    return os.path.join(OUT_DIR, f"chlor_a_{year}.nc")


def process_year(year, paths, lats, lons):
    """
    Load daily files one at a time, accumulating a running nanmean to keep
    peak memory to a single grid (~35 MB) rather than stacking all days.

    Uses Welford-style incremental mean to avoid ever holding more than
    two grids in memory simultaneously:
        mean_n = mean_{n-1} + (x_n - mean_{n-1}) / n
    NaN values are skipped: a separate count grid tracks how many valid
    (non-NaN) observations contributed to each pixel.
    """
    nlat, nlon = len(lats), len(lons)
    mean_grid  = np.zeros((nlat, nlon), dtype=np.float64)
    count_grid = np.zeros((nlat, nlon), dtype=np.int32)

    for p in paths:
        dt = xr.open_datatree(p)
        v  = dt["/"]["chlor_a"].values.astype(np.float32)
        dt.close()

        if LOG_TRANSFORM:
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(v > 0, np.log10(v), np.nan)

        valid = np.isfinite(v)
        count_grid += valid.astype(np.int32)

        # Incremental mean update only where this day is valid
        with np.errstate(invalid="ignore"):
            mean_grid = np.where(
                valid,
                mean_grid + (v - mean_grid) / np.maximum(count_grid, 1),
                mean_grid,
            )

    # Pixels with no valid observations → NaN
    result = np.where(count_grid > 0, mean_grid, np.nan).astype(np.float32)

    # Save as NetCDF
    ds = xr.Dataset(
        {
            "chlor_a": xr.DataArray(
                result,
                dims=["lat", "lon"],
                attrs={
                    "long_name": "Annual mean chlorophyll-a concentration",
                    "units": "log10(mg m^-3)" if LOG_TRANSFORM else "mg m^-3",
                    "log_transformed": int(LOG_TRANSFORM),
                    "n_days_valid_min": int(count_grid.min()),
                    "n_days_valid_max": int(count_grid.max()),
                    "n_files": len(paths),
                },
            ),
            "n_valid_days": xr.DataArray(
                count_grid,
                dims=["lat", "lon"],
                attrs={"long_name": "Number of valid daily observations"},
            ),
        },
        coords={
            "lat": xr.DataArray(lats, dims=["lat"],
                                attrs={"units": "degrees_north"}),
            "lon": xr.DataArray(lons, dims=["lon"],
                                attrs={"units": "degrees_east"}),
        },
        attrs={"year": year, "source": "MODIS-Aqua L3m 9km daily"},
    )

    out_path = composite_path(year)
    ds.to_netcdf(out_path, encoding={
        "chlor_a":       {"dtype": "float32", "zlib": True, "complevel": 4},
        "n_valid_days":  {"dtype": "int16",   "zlib": True, "complevel": 4},
    })
    return out_path, int(count_grid.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int,
                        help="Only process these years (default: all found)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip years whose composite already exists")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    all_files = sorted(glob.glob(FILE_PATTERN))
    if not all_files:
        sys.exit(f"No files matching '{FILE_PATTERN}' in {os.getcwd()}")

    by_year = {}
    for p in all_files:
        by_year.setdefault(year_from_path(p), []).append(p)

    years_to_run = sorted(args.years if args.years else by_year.keys())

    # Pull coords from the first available file
    dt0  = xr.open_datatree(all_files[0])
    lats = dt0["/"]["lat"].values
    lons = dt0["/"]["lon"].values
    dt0.close()

    print(f"Grid: {len(lats)}×{len(lons)}")
    print(f"Years to process: {years_to_run}\n")

    for yr in years_to_run:
        if yr not in by_year:
            print(f"  {yr}: no files found — skipping")
            continue

        out_path = composite_path(yr)
        if args.skip_existing and os.path.exists(out_path):
            print(f"  {yr}: composite already exists — skipping  ({out_path})")
            continue

        paths = by_year[yr]
        print(f"  {yr}: processing {len(paths)} file(s)…", end=" ", flush=True)
        _, max_days = process_year(yr, paths, lats, lons)
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"done  →  {out_path}  ({size_mb:.1f} MB,  max {max_days} valid days/pixel)")

    print(f"\nAll composites written to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
