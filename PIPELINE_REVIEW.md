# Pipeline Review: Landcover Classification vs. RivCross Replication Package

> **Scope of comparison:** `dime-worldbank/smallholder-farm-detection` (this repository) vs. `RivCross/ReplicationPackage` (JavaScript GEE scripts).  
> Both pipelines classify agricultural land cover using Sentinel-2 imagery and Random Forest models inside Google Earth Engine, but they differ substantially in scope, method, and rigor.

---

## 1. Pipeline Structure at a Glance

| Stage | This Pipeline | RivCross Replication Package |
|---|---|---|
| Parameter management | `config.py` (Python) | `00_parameters` (GEE JS module) |
| Study area definition | FAO GAUL / user GeoJSON | Custom river-crossing buffers + Thiessen polygons |
| Candidate sample generation | `01_draw.ipynb` – random/weighted squares | `01a`–`01e` – road-bank geometry + market-access model |
| Training data preparation | `02_train.ipynb` – KML import from Google Earth | `02a_trainingDataCleaning`, `02b_trainingData` – 11 merged training sets |
| Feature engineering | `func.py` (`build_training_timeseries`) | `03a_training_attachFeatures` |
| Model training | `02_train.ipynb` (RF via GEE SMILE) | `03b_training_train` |
| Accuracy assessment | `02b_accuracy_metrics.ipynb` (k-fold ablation) | Confusion matrix export to Drive |
| Classification | `03_classify.ipynb` | `06_classifying` |
| Export | `func.py` (`export_classified`) | `07a`/`07b` (CSV + raster per district) |
| Visualization | `04_plot.ipynb` | None (external tools implied) |
| OSM feature masking | `02a_osm_features.ipynb` | Inline inside `03a`, `06_classifying` |
| Comparison with other datasets | `06_validate.ipynb` (Hansen, Dynamic World, RF vs ground-truth polygons) | `07a` (Dynamic World, Hansen, field survey GPS) |
| Market access / spatial economics | Not present | `01b`–`01e` (full Thiessen + cost-surface model) |
| River/water mask | Via OSM water features | `05_rivermasks` (Hansen datamask) |

---

## 2. Similarities

### 2.1 Core Satellite Data Source
Both pipelines use **Sentinel-2 Surface Reflectance** imagery as the primary spectral input and build **8 six-week median composites** per year to capture seasonal agricultural dynamics.

### 2.2 Feature Set
Both extract the same four core band-derived features per seasonal composite:
- NDVI (B8/B4)
- NDWI (B3/B8)
- Red (B4)
- SWIR2 (B12)

This gives **32 temporal spectral features** (4 bands × 8 seasons) as the backbone of the feature matrix.

### 2.3 Lat/Lon Spatial Features
Both add pixel latitude and longitude as auxiliary input features, resulting in **34 total features** in the baseline configuration.

### 2.4 Cloud and Shadow Masking
Both apply multi-step cloud/shadow masking on Sentinel-2 imagery:
- QA60 bit-flag cloud detection
- Brightness- and NDMI-based cloud scoring
- Shadow detection

### 2.5 Random Forest via GEE SMILE
Both train a Random Forest classifier using GEE's built-in `ee.Classifier.smileRandomForest()` with comparable hyperparameters (500 trees in RivCross; 50 trees by default here, configurable).

### 2.6 OSM Masking Layers
Both mask out:
- Roads (buffered ~10 m)
- Settlements / towns
- Water bodies

### 2.7 80/20-Style Train/Validation Split
Both hold out a portion of the labeled data (polygon-level) for validation and report confusion matrices.

### 2.8 GEE Asset Export
Both export the trained classifier and output classification rasters as GEE assets for downstream use.

### 2.9 Study Region Overlap
Both were developed and tested in Mozambique (Nampula / Zambezia provinces).

---

## 3. Differences

### 3.1 Programming Language
| | This Pipeline | RivCross |
|---|---|---|
| Language | Python (Jupyter + `ee` Python API) | JavaScript (GEE Code Editor) |
| Portability | Runs locally or on Colab | GEE Code Editor only |
| Orchestration | Sequential notebook cells | Modular GEE scripts |

### 3.2 Scope and Purpose
- **This pipeline** is a **general-purpose land cover classifier** designed to be reused across countries, years, and project settings by editing `config.py`.
- **RivCross** is a **research-specific pipeline** built to measure the causal effect of river crossing infrastructure on agricultural land use. Classification is one component within a broader spatial economics analysis.

### 3.3 Sample Generation Strategy
| | This Pipeline | RivCross |
|---|---|---|
| Approach | Random / road-proximity-weighted squares | Road-bank geometry, Thiessen polygons, cost surface |
| Spatial structure | Independent of crossings | Explicitly structured around river crossing buffers (5 km) |
| Market access | Not modeled | Full market-access model (Σ pop/dist^θ) with theta sensitivity analysis |

### 3.4 Training Data Collection
| | This Pipeline | RivCross |
|---|---|---|
| Source | Single user-drawn KML from Google Earth Web | 11 independently drawn training sets merged and deduplicated |
| Volume | User-defined polygon count | ~11 training sets across Nampula/Zambezia |
| Reproducibility | Config-driven, single import | Full deduplication pipeline on `.geo` properties |

### 3.5 Feature Engineering Depth
| Feature | This Pipeline | RivCross |
|---|---|---|
| Sentinel-2 indices (NDVI, NDWI, B4, B12) | ✓ (8 seasons) | ✓ (8 seasons) |
| Lat/Lon | Optional (`USE_LAT_LON`) | ✓ (always) |
| Google Satellite Embeddings | ✓ Optional (64 bands) | ✗ Not used |
| CHIRPS rainfall | ✓ Optional (8 periods) | ✗ Not used |
| ERA5 temperature | ✓ Optional (8 periods) | ✗ Not used |
| TerraClimate | ✓ Optional | ✗ Not used |
| Valid period count | ✓ (1 band) | ✗ Not used |
| DEM / slope | ✗ | Exported in `07b` but not a classifier input |
| Population density | ✗ (mask only) | Used as mask (pop > 50) AND exported ancillary |
| Soil organic carbon | ✗ | Exported in `07b` (ISDA + OpenLandMap) |

### 3.6 Cloud Masking Implementation

**Shared origin:** The 5-criterion multi-band cloud scoring algorithm (blue brightness, aerosol, visible sum, NDMI moisture, NDSI snow exclusion — all rescaled and min-reduced to a 0–100 score with threshold 30) is **identical in both pipelines**. This pipeline inherited that algorithm from RivCross.

| | This Pipeline | RivCross |
|---|---|---|
| Primary method | `COPERNICUS/S2_CLOUD_PROBABILITY` (s2cloudless ML model, prob ≥ 40% masked) | QA60 + 5-criterion multi-band score |
| QA60 cirrus bit (11) | Primary uses bit 10 only; fallback uses bits 10 + 11 | Always bits 10 + 11 |
| Multi-band cloud score | Fallback only (`mask_s2_clouds()`) | Always applied |
| Score threshold | Fixed 30/100 | Fixed 30/100 |
| Adaptive CLOUDY_PIXEL_PERCENTAGE | ✓ Auto-escalates 20% → 50% → 80% | ✗ Fixed filter |
| Morphological dilation after masking | ✗ Not applied | ✓ `focal_max(1.5 km)` expands cloud edges, then `focal_min(0.5 km)` contracts to remove halos |
| Shadow masking | ✗ Not explicit | ✓ Temporal dark-pixel outlier detection |

### 3.7 Random Forest Hyperparameters
| Parameter | This Pipeline | RivCross |
|---|---|---|
| `numberOfTrees` | 100 (default, configurable) | 500 |
| `minLeafPopulation` | 5 (default) | 500 |
| `bagFraction` | 0.5 | Default |
| `maxNodes` | None (unlimited) | Default |
| Seed | 42 | 2711 |

### 3.8 Accuracy Assessment
| | This Pipeline | RivCross |
|---|---|---|
| Method | K-fold CV: 5-fold in `02_train.ipynb` / `05_working_example.ipynb`; 3-fold in `02b_accuracy_metrics.ipynb` (polygon-level aggregation also available) | Single 80/20 split |
| Feature ablation study | ✓ 8 feature combinations tested in `02b_accuracy_metrics.ipynb` | ✗ |
| Comparison with external datasets | ✓ `06_validate.ipynb` (Hansen, Dynamic World, RF vs ground-truth polygons at 30 m) | ✓ Dynamic World, Hansen, field GPS surveys |
| Field survey validation | ✗ | ✓ `07a_exporting_surveyDistricts` |

### 3.9 Classification Scope
| | This Pipeline | RivCross |
|---|---|---|
| Spatial coverage | User-defined ROI (single region) | 10 districts in Nampula + Zambezia |
| Temporal coverage | Single `PREDICT_YEAR` | Multi-year (2020–2024) |
| Processing unit | Full ROI or tiled grid | Per-district tiling |
| Per-pixel vs. polygon | Per-pixel | Per-pixel (+ per-polygon variant in `03_training_perPixel`) |

### 3.10 Export Strategy
| | This Pipeline | RivCross |
|---|---|---|
| Formats | GEE asset (5 methods: `gee_asset`, `origres`, `nn`, `mode`, `max`) | GEE asset + Google Drive CSV/SHP |
| Ancillary data export | ✗ | ✓ DEM, rainfall, population, soil, roads, boundaries |
| Survey-point extraction | ✗ | ✓ LC values at GPS checkpoints (`07a`) |

### 3.11 Water / River Masking
| | This Pipeline | RivCross |
|---|---|---|
| Source | OSM water features (optional) | Hansen Global Forest Change datamask (`05_rivermasks`) |
| Method | GeoDataFrame mask applied before feature building | Raster water mask applied during classification |

---

## 4. Features Present in RivCross but Missing from This Pipeline

These are capabilities in RivCross that could strengthen this pipeline or are worth considering:

### 4.1 Multi-Year / Multi-Temporal Classification
RivCross classifies **2020–2024** (5 years), enabling change detection and temporal analysis. This pipeline targets a single `PREDICT_YEAR` with no built-in loop or change-detection step.

### 4.2 Morphological Cloud Dilation
After generating the binary cloud mask, RivCross applies two morphological operations in `06_classifying`:
```javascript
var dilated    = cloudMask.focal_max(1.5, 'circle', 'km');  // expand mask 1.5 km to catch cloud edges
var contracted = dilated.focal_min(0.5, 'circle', 'km');    // shrink back 0.5 km to reduce over-masking
image = image.updateMask(contracted.not());
```
This removes cloud-edge contamination and shadow halos that QA60 and the cloud score miss. This pipeline applies neither `focal_max` nor `focal_min` after its `s2cloudless` probability mask, so cloud-edge pixels may leak into composites.

### 4.3 Spatial Economics / Causal Infrastructure Analysis
RivCross includes a complete **market access model**:
- Road cost surfaces (01b)
- Bank-level Thiessen polygon assignment (01d)
- Market access = Σ(population / distance^θ) with theta sensitivity (01e)

This is out of scope for this pipeline's general classification purpose, but relevant for any research linking land cover to infrastructure.

### 4.4 Population Density as a Classification Mask
RivCross excludes pixels with **population density > 50** (Facebook demographics) during classification. This pipeline uses OSM towns/roads for settlement masking but does not apply a continuous population raster mask, which may leave peri-urban agricultural pixels misclassified.

### 4.5 Soil and Ancillary Data Export
RivCross exports soil organic carbon (ISDA + OpenLandMap), SRTM DEM, and rainfall as ancillary layers alongside the classification. This pipeline has no equivalent ancillary export step, which limits downstream analysis options.

### 4.6 Per-Pixel vs. Per-Polygon Training Variant
RivCross maintains both `03_training` (polygon-level) and `03_training_perPixel` variants. This pipeline trains on pixel samples from polygon regions but does not expose a pure per-pixel training path.

### 4.7 Multi-Source Training Data Merging and Deduplication
RivCross merges 11 independently drawn training sets with explicit deduplication on `.geo` (geometry hash). This pipeline imports a single KML from one labeling session, making it more susceptible to geographic overlap between sessions if multiple labelers or rounds are used.

### 4.8 District-Level Tiling for Large Regions
RivCross processes classification by administrative district (10 districts) to stay within GEE computation limits. This pipeline offers tiled export but does not enforce district-level processing during feature building, which may cause memory issues at national scale.

---

## 5. Features Present in This Pipeline but Not in RivCross

These are strengths of this pipeline relative to RivCross:

### 5.1 Google Satellite Embeddings (64 Bands)
`USE_EMBEDDINGS=True` adds 64-band learned spatial representations from Google's satellite foundation model. RivCross does not use embeddings. The ablation study in `02b` shows these substantially improve accuracy.

### 5.2 Climate Features (CHIRPS / ERA5 / TerraClimate)
Optional rainfall (8 periods, CHIRPS) and temperature (8 periods, ERA5) features can be added. RivCross relies solely on optical spectral features.

### 5.3 Adaptive Cloud Threshold Fallback
`get_band_composite()` automatically escalates the cloud cover threshold (20% → 50% → 80%) when composites are empty. RivCross uses a fixed threshold with no fallback.

### 5.4 K-Fold Cross-Validation with Feature Ablation
`02b_accuracy_metrics.ipynb` runs 3-fold CV across 8 feature combinations, providing a rigorous, reproducible ablation study. It also adds a **polygon-level accuracy** section: pixels are aggregated per polygon by the proportion predicted class 1, and an optimal threshold (default 0.4) is selected to maximise polygon-level F1. RivCross does a single train/validation split with no ablation.

### 5.5 External Product Comparison
`06_validate.ipynb` evaluates Hansen, Dynamic World, and the RF classifier side-by-side against held-out ground-truth polygons. All three products are sampled at the same 30 m Hansen-grid centers; Dynamic World and RF use nearest-neighbor values. Only locations with valid predictions from all three are scored, and results are pixel-weighted. RivCross has an equivalent comparison but also includes field GPS survey checkpoints.

### 5.6 Weighted Sample Generation (Road + Forest Proximity)
`create_weighted_square_polygons()` scores candidates based on road proximity (2×) and forest density (0.1× in dense forest), ensuring training samples are more likely to be near agricultural areas. RivCross places training polygons manually.

### 5.7 Python API / Colab Portability
The Python API enables running the pipeline on Colab or locally without the GEE Code Editor. RivCross is tied to the GEE JavaScript environment.

### 5.8 Configurable Multi-Export Methods
Five export methods (`gee_asset`, `origres`, `nn`, `mode`, `max`) give flexibility for different resolution and aggregation needs. RivCross exports are hard-coded per district.

### 5.9 Valid Period Count Feature
A `valid_period_count` band (1–8) is added to track data quality per pixel, which can be used downstream to flag low-quality classifications. RivCross does not track this.

---

## 6. Summary Assessment

| Dimension | This Pipeline | RivCross |
|---|---|---|
| **Generalizability** | ✓ High — config-driven, any country/year | ✗ Low — hardcoded to Mozambique crossings |
| **Feature richness** | ✓ High — embeddings, climate, valid count | Moderate — 34 spectral+spatial features |
| **Reproducibility** | Moderate — single KML import | ✓ High — 11 merged/deduplicated training sets |
| **Accuracy rigor** | ✓ High — k-fold + 8-combination ablation | Moderate — single split, external validation |
| **External validation** | ✓ Dynamic World, Hansen | ✓ Dynamic World, Hansen, GPS surveys |
| **Multi-temporal output** | ✗ Single year | ✓ 2020–2024 |
| **RF hyperparameters** | Moderate (100 trees, minLeaf=5, maxNodes=None) | ✓ Stronger (500 trees, minLeaf=500) |
| **Cloud masking robustness** | ✓ Adaptive + s2cloudless | Moderate — fixed, with spatial dilation |
| **Spatial economics** | ✗ Out of scope | ✓ Full market-access model |
| **Ancillary data** | ✗ Not exported | ✓ DEM, soil, population, rainfall |
