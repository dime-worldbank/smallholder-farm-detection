# Land Cover Classification with Google Earth Engine

## Technical Documentation

---

## Steps
* Build training polygons
* Optionally prepare OSM feature masks (roads, water, buildings)
* Generate Sentinel-2 composites + indices
* Build temporal feature stacks
* Optionally add satellite embeddings
* Sample training data (pixel-level, polygon-level split)
* Train classifier with k-fold cross-validation
* Build prediction composite
* Classify + export tiled output

## Code Structure

| Notebook | Purpose |
|---|---|
| `config.py` | Configuration |
| `func.py` | Helper functions |
| `01_draw.ipynb` | Generate candidate polygons and draw labelled polygons for class of interest |
| `02a_osm_features.ipynb` | Download and prepare OSM features (roads, water, buildings) for masking |
| `02_train.ipynb` | Load labelled polygons, extract satellite features, mask confounding features, train a Random Forest classifier, and export results |
| `03_classify.ipynb` | Import composite image and classifier, run classifier and export classified image |
| `04_plot.ipynb` | Import and visualize the classified image |
| `05_working_example.ipynb` | Presents sample code and examples |

---

## Prerequisites

The user will need a registered [Google Earth Engine](https://earthengine.google.com/) account.

---

## Data Availability

Sentinel-2 imagery is available from 2015 onward. Google Satellite Embeddings are annual composites derived from the same Sentinel-2 imagery and share the same temporal coverage. Both sources are accessed via Google Earth Engine.

Note that Satellite Embeddings are produced annually, so each year is represented by a single embedding layer rather than sub-annual composites. Sentinel-2, by contrast, is available at 5-day revisit frequency.

---

## Notebook 1 : `01_draw.ipynb`

### What it does

1. **Selects a Region of Interest (ROI)** : loads a region boundary from the FAO GAUL dataset via GEE. Change the `ADM1_NAME` filter to use a different region or `ADM2_NAME` for a sub-region.

2. **Generates random candidate polygons** : three functions are available to place `n` non-overlapping polygons within the ROI. Results are exported as `drawn_polygons.geojson/.kml`.
   - `create_square_polygons()` — uniform random squares
   - `create_area_polygons()` — uniform random convex polygons of a target area
   - `create_weighted_square_polygons()` — squares weighted to favour locations near roads and away from dense forest, using OSM roads and the Hansen Global Forest Change dataset

3. **Manual labelling : Class 1 and Class 0 in Google Earth** : polygons can be drawn in Google Earth Web and loaded back in as a `.kml` file. See the [Google Earth Web Tutorial](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/ge_guide.md).

## Notebook 2 : `02_train.ipynb`

### What it does

1. **Loads labelled polygons** : reads the labelled polygons drawn in Google Earth.

2. **Builds a time series composite** : for each polygon's year, 8 six-week Sentinel-2 median composites are built across the calendar year using `build_training_timeseries`. Each period produces 4 bands (NDVI, NDWI, B4, B12) with multi-threshold cloud masking. Optionally, 64-band Google Satellite Embeddings, latitude, longitude, a valid pixel count band, and 16 climate bands (8 rainfall + 8 temperature periods from CHIRPS/ERA5) are appended.

3. **Masks confounding features** : roads, water bodies, and buildings (prepared in `02a_osm_features.ipynb`) are optionally buffered and masked before sampling, preventing the classifier from learning from pixels unrelated to the target class.

4. **Extracts training samples** : `sampleRegions()` samples per-pixel feature values from the composite at the polygon locations (default 10 m). The split is done at polygon level before sampling, so all pixels from a given polygon land in the same train or test set preventing spatial leakage.

5. **Trains and evaluates a Random Forest classifier** : using `ee.Classifier.smileRandomForest`. A 70/30 polygon-level train/test split and a 5-fold cross-validation (folds assigned at polygon level) are both run, reporting accuracy, precision, recall, F1, and kappa. The final classifier is retrained on all data and exported as a GEE asset.

### Training bands

| Feature group | Bands | Notes |
|---|---|---|
| Sentinel-2 time series | 32 | 8 periods × 4 bands (NDVI, NDWI, B4, B12) |
| Valid period count | 1 | Number of periods with valid (unmasked) data |
| Coordinates | 2 | longitude, latitude |
| Climate | 16 | 8 rainfall periods (CHIRPS) + 8 temperature periods (ERA5) |
| Satellite embeddings | 64 | `USE_EMBEDDINGS = True` in `config.py` |

Full feature vector: **115** with embeddings, **51** without.

---

## Notebook 3 : `03_classify.ipynb`

### What it does

1. **Loads the trained classifier** : imports the Random Forest classifier from the GEE asset exported by `02_train.ipynb`.

2. **Builds a prediction composite** : assembles the same feature structure as training (time series, embeddings, coordinates, climate) for `PREDICT_YEAR` across the full ROI using `build_prediction_composite`.

3. **Classifies and exports** : runs the classifier across the ROI and exports the result in tiles. The export method is controlled by `EXPORT_METHOD` in `config.py`:

| Method | Destination | Resampling |
|---|---|---|
| `gee_asset` | Single GEE Asset | Nearest-neighbour to `EXPORT_SCALE` |
| `local_origres` | Google Drive | None (native 10 m) |
| `local_nn` | Google Drive | Nearest-neighbour to `EXPORT_SCALE` (default) |
| `local_mode` | Google Drive | Majority-class aggregation to `EXPORT_SCALE` |
| `local_max` | Google Drive | Max-class aggregation to `EXPORT_SCALE` |

---

## Notebook 4 : `04_plot.ipynb`

### What it does

1. **Imports the classified tiles** : reads the exported GeoTIFF tiles from Google Drive (or GEE asset) and merges them into a single raster for the full ROI.

2. **Visualizes the classification** : plots the classified image with a colour legend (Class 0 = gray, Class 1 = green) and overlays the ROI boundary.

---

## Outputs

| File | Description |
|---|---|
| `rf_classifier` (GEE Asset) | Trained Random Forest classifier |
| `classified_{REGION}_{YEAR}` (GEE Asset) | Classified raster tiles exported as GEE assets (`gee_asset` method) |
| `classified_{REGION}_{YEAR}_tile{i}` (Google Drive) | Classified raster tiles exported via GEE batch tasks (`local_*` methods) |
