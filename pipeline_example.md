# Pipeline Example: One Pixel Through the Full Classification

This example traces a single pixel at **(-15.3°S, 35.2°E)** — a maize field in central Mozambique — through the entire pipeline for prediction year 2022.

---

A **scene** is one single Sentinel-2 image capture. Every time the satellite passes over Mozambique it takes a snapshot — that is one scene. In a 6-week window you might get 8–12 scenes depending on the orbit and cloud cover. Each scene covers the same area but on a different day.

---

## Step 1 — Scene-Level Filter

GEE finds 5 Sentinel-2 scenes covering this pixel in **Period 3 (Mar 26 → May 07)**:

| Scene | Date   | CLOUDY_PIXEL_PERCENTAGE | Result              |
|-------|--------|-------------------------|---------------------|
| A     | Apr 02 | 12%                     | ✓ passes (< 20%)   |
| B     | Apr 07 | 45%                     | ✗ dropped entirely  |
| C     | Apr 12 | 8%                      | ✓ passes            |
| D     | Apr 22 | 15%                     | ✓ passes            |
| E     | May 01 | 18%                     | ✓ passes            |

Scene B is dropped before any pixel-level work. The remaining 4 scenes proceed to pixel-level masking.

---

## Step 2 — Pixel-Level Cloud Masking (`mask_s2_clouds`)

`mask_s2_clouds` runs on each remaining scene using QA60 + cloud score. For our specific pixel:

| Scene | Date   | Pixel condition | mask | NDVI | NDWI | B4   | B12  |
|-------|--------|-----------------|------|------|------|------|------|
| A     | Apr 02 | clear           | 1    | 0.68 | 0.21 | 0.08 | 0.05 |
| C     | Apr 12 | cloudy          | 0    | —    | —    | —    | —    |
| D     | Apr 22 | clear           | 1    | 0.73 | 0.23 | 0.07 | 0.04 |
| E     | May 01 | clear           | 1    | 0.62 | 0.19 | 0.09 | 0.06 |

Scene C happened to be cloudy at this exact location even though the whole scene passed the 20% filter. All bands of that pixel are masked together — you cannot have B4 masked but NDVI valid for the same pixel in the same scene.

---

## Step 3 — `.median()` Composite for Period 3

GEE aggregates only the unmasked observations (scenes A, D, E). Scene C is skipped.

```
NDVI:  median(0.68, 0.73, 0.62) = 0.68
NDWI:  median(0.21, 0.23, 0.19) = 0.21
B4:    median(0.08, 0.07, 0.09) = 0.08
B12:   median(0.05, 0.04, 0.06) = 0.05
```

Period 3 result: `ndvi_3=0.68, ndwi_3=0.21, b4_3=0.08, b12_3=0.05, mask=1`

---

Now consider **Period 6 (Jul 30 → Sep 10)**. Three scenes pass the scene filter but our pixel is cloudy in all of them:

| Scene | Date   | Pixel condition | mask |
|-------|--------|-----------------|------|
| F     | Aug 05 | cloudy          | 0    |
| G     | Aug 15 | cloudy          | 0    |
| H     | Aug 25 | cloudy          | 0    |

```
median(null, null, null) = null  →  mask=0, no value for period 6
```

---

## Step 4 — `valid_period_count` via `.mask()`

Before `.unmask(0)` runs, we read the mask value of `ndvi` for each period. This is the key step — it captures whether each period had a real observation while the mask information is still intact.

| Period | Dates         | mask value |
|--------|---------------|------------|
| 1      | Jan–Feb       | 1          |
| 2      | Feb–Mar       | 1          |
| 3      | Mar–May       | 1          |
| 4      | May–Jun       | 1          |
| 5      | Jun–Jul       | 1          |
| 6      | Jul–Sep       | 0  ← cloudy|
| 7      | Sep–Oct       | 1          |
| 8      | Oct–Dec       | 1          |

```
sum = 7  →  valid_period_count = 7
```

---

## Step 5 — `.unmask(0)` Fills the Gap

Period 6 had no valid observations. After `.unmask(0)`, those null values are filled with 0:

```
ndvi_6 = 0
ndwi_6 = 0
b4_6   = 0
b12_6  = 0
```

The `valid_period_count = 7` band tells the RF that these zeros are fill values, not real surface reflectance. A pixel with `valid_period_count = 2` and many zero values is a different situation from a pixel with `valid_period_count = 8` and `ndvi = 0` (which is genuinely bare soil).

---

## Step 6 — Full Feature Vector

The RF receives 115 features for this pixel (with embeddings):

### Spectral time series (32 bands)

| Period | Dates   | NDVI | NDWI | B4   | B12  | Notes              |
|--------|---------|------|------|------|------|--------------------|
| 1      | Jan–Feb | 0.45 | 0.12 | 0.10 | 0.06 | wet season green-up|
| 2      | Feb–Mar | 0.55 | 0.15 | 0.09 | 0.05 |                    |
| 3      | Mar–May | 0.68 | 0.21 | 0.08 | 0.05 | peak crop growth   |
| 4      | May–Jun | 0.61 | 0.18 | 0.09 | 0.06 | harvest            |
| 5      | Jun–Jul | 0.32 | 0.08 | 0.14 | 0.09 | post-harvest       |
| 6      | Jul–Sep | 0.00 | 0.00 | 0.00 | 0.00 | cloudy → filled 0  |
| 7      | Sep–Oct | 0.21 | 0.05 | 0.17 | 0.11 | dry season         |
| 8      | Oct–Dec | 0.38 | 0.10 | 0.12 | 0.07 | next wet season    |

### Climate time series (16 bands)

| Period | rainfall_pN (mm/day) | temp_pN (°C) |
|--------|----------------------|--------------|
| 1      | 4.2                  | 26.1         |
| 2      | 3.8                  | 25.8         |
| 3      | 2.1                  | 24.9         |
| 4      | 0.4                  | 23.2         |
| 5      | 0.1                  | 21.8         |
| 6      | 0.1                  | 22.3         |
| 7      | 0.3                  | 23.1         |
| 8      | 2.9                  | 25.4         |

### Ancillary features (3 bands)

```
longitude           =  35.2
latitude            = -15.3
valid_period_count  =  7
```

### Embeddings (64 bands, if USE_EMBEDDINGS=True)

```
A00=0.23, A01=0.11, A02=0.34, ... A63=0.45
```

**Total: 32 + 16 + 3 + 64 = 115 features**

---

## Step 8 — RF Classification

The RF sees a clear phenological signature:

```
Jan–Feb:  NDVI=0.45  (green-up at start of wet season)
Mar–May:  NDVI=0.68  (peak crop growth)
May–Jun:  NDVI=0.61  (senescence, harvest)
Jun–Jul:  NDVI=0.32  (post-harvest bare soil)
Sep–Oct:  NDVI=0.21  (dry season)
Oct–Dec:  NDVI=0.38  (next wet season starting)
```

Period 6 is still part of the feature vector — it just contributes zeros. The RF sees those zeros and also sees valid_period_count = 7, which signals that one period had no real data. The RF was trained on labeled pixels that also had cloudy periods and zero-filled values, so it has learned to discount those zeros rather than interpret them as genuine bare soil.

This rise → peak → fall → low pattern across the wet and dry season is the phenological signature of rain-fed annual cropland. The RF, having learned this pattern from training polygons labelled `field=1`, outputs:

```
prediction = 1  (cropland)  ✓
```

`valid_period_count = 7` means the RF is working with real spectral data in 7 of 8 periods — this is a high-confidence prediction. Had `valid_period_count` been 2, the RF would lean more heavily on lat/lon, climate, and embeddings to make the call rather than the spectral time series.