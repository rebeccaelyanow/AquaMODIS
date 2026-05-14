# AquaMODIS

**Time series analysis of ocean chlorophyll-a from NASA MODIS-Aqua satellites**

This project processes daily Level-3 MODIS-Aqua chlorophyll-a files into compact annual composites, then computes pixel-wise and regional trend statistics across ocean biomes — including Mann-Kendall tests, Theil-Sen slopes, and quadratic acceleration analysis.

---

## Overview

The pipeline runs in two steps:

1. **`chl_preprocess.py`** — reads raw daily NetCDF files and collapses each year into a single memory-efficient annual composite (≈35 MB each vs ≈4 GB for all daily files).
2. **`chl_figures.py`** — loads the composites, runs trend analyses, and saves three publication-ready figures.

---

## Requirements

Install dependencies with:

```bash
pip install numpy xarray scipy matplotlib cartopy
```

---

## Data

You can use the pre-processed files available in composites/. Using the data in composites/ will allow youto skip the chl_preprocess.py step. If you want the most complete and up-to-date data, you need MODIS-Aqua daily Level-3 mapped chlorophyll-a files at 9 km resolution. Files must follow this naming convention:

```
AQUA_MODIS.YYYYMMDD.L3m.DAY.CHL.chlor_a.9km.nc
```

These can be downloaded from [NASA Ocean Color](https://oceancolor.gsfc.nasa.gov/l3/) (requires a free Earthdata account). Place all daily files in the **same directory** as the scripts.

---

## Usage

### Step 1 — Preprocess daily files into annual composites

```bash
python chl_preprocess.py
```

This will find all files matching the expected filename pattern in the current directory and write one composite per year to `composites/chlor_a_YYYY.nc`.

**Optional flags:**

```bash
# Re-process specific years only
python chl_preprocess.py --years 2023 2024

# Skip years whose composite already exists on disk
python chl_preprocess.py --skip-existing
```

The preprocessor uses an incremental (Welford-style) nanmean so that peak memory stays at roughly one grid in memory at a time, regardless of how many daily files a year contains. Values are log₁₀-transformed before averaging by default (controlled by `LOG_TRANSFORM = True` near the top of the file).

### Step 2 — Run trend analysis and generate figures

```bash
python chl_figures.py
```

This reads all composites from `composites/` and writes three figures to the current directory.

---

## Outputs

| File | Description |
|------|-------------|
| `chlor_a_mk_slope.png` | Global map of Theil-Sen trend slopes (Δ log₁₀(Chl-a) per decade), using a custom blue–green diverging colormap |
| `chlor_a_global_trend.png` | Global ocean time series with OLS linear fit, quadratic fit, Gaussian smoothing, Mann-Kendall statistics, and a biome-level slope bar chart |
| `chlor_a_regional_trends.png` | 4 biomes × 2 hemispheres panel of regional time series, each annotated with OLS and Mann-Kendall results |

A summary table is also printed to the console with slope, p-value, trend classification, and acceleration status for each region.

---

## Analysis details

**Biome definitions** (by absolute latitude):

| Biome | Latitude range |
|-------|---------------|
| Tropical | 0°–15° |
| Subtropical | 15°–40° |
| Subpolar | 40°–60° |
| Polar | 60°–75° |

Statistics are computed for each biome in both hemispheres, plus the global ocean.

**Trend statistics computed per region:**
- OLS linear regression (slope, r, p-value)
- Mann-Kendall test (S statistic, Z score, p-value)
- Quadratic fit with significance test for acceleration/deceleration

**Pixel-wise statistics (for the slope map):**
- Mann-Kendall S score and p-value computed vectorised over all ocean pixels
- Theil-Sen median slope (chunked to limit memory usage), reported per decade
- Pixels with fewer than 20 valid years are masked out
