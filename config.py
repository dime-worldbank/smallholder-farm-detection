# ==============================================
# Set Configuration
# ==============================================

## General setup
GEE_PROJECT     = 'landcover-499315' # your GEE project name
SEED            = 42 # random state for reproducibility

## Region of interest
COUNTRY         = 'Mozambique' # country of interest (ADM0 level)
REGION          = 'Zambezia' # region of interest (ADM1 level)

## Bands to use for training the classifier
USE_EMBEDDINGS  = True # whether to use alpha embeddings as additional features for training and classification
CLIMATE_SOURCES = None # climate data sources: 'chirps', 'era5', 'terraclimate'
TRAIN_BANDS     = ['NDVI', 'NDWI', 'B4', 'B12'] # Indices from Sentinel-2 to use for training the classifier

## Image masking parameters
CLOUDS          = 20 # 20% cloud cover threshold for image selection i.e. image is dropped if more than 20% of pixels are cloudy
MASK_FEATURES   = None # GeoPandas DataFrame for features to mask or None if no masking is required

## Export paramegers
EXPORT_SCALE    = 10 # spatial resolution (in meters) for exporting training data
GRID_SIZE_KM    = 100 # size of grid cells (in km) for exporting classified image
EXPORT_METHOD   = 'gee_asset' # export methods: 'gee_asset' | 'local_origres' | 'local_nn' | 'local_mode' | 'local_max'
PREDICT_YEAR    = 2025 # year for which to build prediction composite and classify land cover

## Random Forest classifier parameters
RF_N_TREES      = 100 # number of decision trees in the forest
RF_MIN_LEAF_POP = 5 # minimum number of pixels in a leaf node
RF_BAG_FRACTION = 0.5 # fraction of pixels to use for each tree (bagging)
RF_MAX_NODES    = None # maximum number of nodes per tree (None = unlimited)

## GEE Asset IDs for saving outputs
CLASSIFIER_ASSET_ID    = f'projects/{GEE_PROJECT}/assets/rf_classifier' # GEE asset ID for saving the classifier
TRAINING_DATA_ASSET_ID = f'projects/{GEE_PROJECT}/assets/training_data' # GEE asset ID for saving the trained model
COMPOSITE_ASSET_ID     = f'projects/{GEE_PROJECT}/assets/composite_{REGION}_{PREDICT_YEAR}' # GEE asset ID for saving the prediction composite
CLASSIFIED_ASSET_ID    = f'projects/{GEE_PROJECT}/assets/classified_{REGION}_{PREDICT_YEAR}' # GEE asset ID for saving the classified image