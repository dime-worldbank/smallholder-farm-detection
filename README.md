# Landcover Classification

This repository provides an end-to-end pipeline for mapping smallholder agricultural land cover using Sentinel-2, AlphaEarth embeddings and a Random Forest classifier trained in Google Earth Engine. It covers candidate polygon generation, manual labelling, model training with cross-validation, prediction, and export. The pipeline streamlines the workflow by enabling the user to access, process, and utilize geospatial datasets from the Google Earth Engine repository for developing and refining landcover classification models. 

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Last Commit](https://img.shields.io/github/last-commit/dime-worldbank/smallholder-farm-detection)
![Google Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-4285F4?logo=google&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)


## Pipeline
  
```
01_draw.ipynb        Generate candidate sampling locations across the region of interest
       ↓
02_train.ipynb       Label polygons in Google Earth, train and evaluate classifier
       ↓
03_classify.ipynb    Build prediction composite, classify, export map
       ↓
04_plot.ipynb        Visualize the classified image
```
 
Optional: `02a_osm_features.ipynb` downloads roads and water bodies for masking, and `02b_accuracy_metrics.ipynb` compares different feature combinations.
 
---
 
## Features
 
- **Sentinel-2 time series** — 8 six-week median composites per year, capturing full seasonal dynamics
- **Google Satellite Embeddings** — optional 64-band learned representations that substantially improve accuracy
- **Climate features** — optional per-period rainfall and temperature
- **Spatial features** — pixel coordinates encoding geographic context
- **Flexible export** — single GEE asset or tiled Drive export at any resolution
---
 
## Quick start
 
### 1. Set up Google Earth Engine
 
Go to [earthengine.google.com](https://earthengine.google.com/) and register a Cloud project. Select commercial or non-commercial use as appropriate.
 
### 2. Install dependencies
 
```bash
pip install -r requirements.txt
```
 
### 3. Configure
 
Edit `config.py` — this is the **only file to be changed** to adapt the pipeline to a new country, year, or project.
 
### 4. Run the notebooks in order
 
Open the following notebooks and run in order. Each notebook imports from `config.py` and `func.py`.
 
---
 
## Notebooks
 
| Notebook | What it does | Open |
|---|---|---|
| [`01_draw.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/01_draw.ipynb) | Generate candidate sampling locations across the region | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/01_draw.ipynb) |
| [`02a_osm_features.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/02a_osm_features.ipynb) | Download roads and water bodies for masking (optional) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/02a_osm_features.ipynb) |
| [`02_train.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/02_train.ipynb) | Train and evaluate the Random Forest classifier | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/02_train.ipynb) |
| [`03_classify.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/03_classify.ipynb) | Classify new year/region and export the map | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/03_classify.ipynb) |
| [`04_plot.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/04_plot.ipynb) | Visualize the classified image | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/04_plot.ipynb) |
 
For labelling training polygons in Google Earth Web, see the [Google Earth Web Guide](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/ge_guide.md).
 
For technical details see the [TECHNICAL_README.md](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/TECHNICAL_README.md)

A **working example** is presented in [`05_working_example.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/05_working_example.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/05_working_example.ipynb) 

Out-of-sample **validation** against off-the-shelf landcover products is presented in [`06_validate.ipynb`](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/06_validate.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dime-worldbank/smallholder-farm-detection/blob/main/06_validate.ipynb), which benchmarks the RF classifier against Hansen Global Forest Change and Dynamic World on held-out reference polygons. The RF is trained on polygons outside the province of Zambezia and evaluated on held-out polygons in Zambezia. All three products are sampled at the same 30 m Hansen-grid centers, and only locations where all three yield a valid prediction are scored. Metrics reported include crop recall, natural vegetation recall, precision, F1, and accuracy.
 
---
 
## Requirements
 
- Google Earth Engine account with a registered Cloud project
- Python >= 3.9
- See `requirements.txt` for package dependencies
---
 
## License