# ==============================================
# Helper functions
# add warnings 
# ==============================================

import ee
import geemap
import geopandas as gpd
import os
import random
from shapely.geometry import shape, box, Point, Polygon, mapping, MultiPolygon, GeometryCollection
from shapely.ops import unary_union
import matplotlib.pyplot as plt
import folium
import pyproj
from shapely.ops import transform
import pandas as pd
import numpy as np
import rasterio
from rasterio import features
import time
import datetime
import math
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import requests
from PIL import Image as PILImage
import io

# ---------------------------------------------------------
# convert GeoDataFrame to Earth Engine FeatureCollection
# ---------------------------------------------------------
def gdf_to_ee(gdf, properties=None):
    """
    Convert GeoDataFrame to Earth Engine FeatureCollection (EPSG:4326)
    """
    features = []

    # if gdf empty then print error
    if gdf.empty:
        raise ValueError("GeoDataFrame is empty. Cannot convert to Earth Engine FeatureCollection.")

    for _, row in gdf.iterrows():
        geom_json = mapping(row.geometry)
        ee_geom = ee.Geometry(geom_json)
        feat = ee.Feature(ee_geom)
        if properties:
            for prop in properties:
                feat = feat.set(prop, row[prop])
        features.append(feat)
    return ee.FeatureCollection(features)

# ---------------------------------------------------------
# create random square polygons of specified area within an ROI
# ---------------------------------------------------------
def create_square_polygons(roi, n, area_m2, seed=None):
    """
    Create n random polygons within the ROI.

    Inputs:
    roi : Shapely Polygon or MultiPolygon (EPSG:4326)
    n : Number of squares (int)
    area_m2 : Area of each square in square metres (float)
    seed : Random seed for reproducibility (int)
    """

    if seed is not None:
        random.seed(seed)

    # check if geometry is valid
    if isinstance(roi, gpd.GeoDataFrame) or isinstance(roi, gpd.GeoSeries):
        if roi.crs is None or roi.crs.to_string() != "EPSG:4326":
            raise ValueError("ROI must have CRS EPSG:4326")
        roi_geom = unary_union(roi.geometry)
    elif isinstance(roi, (Polygon, MultiPolygon)):
        roi_geom = roi
    else:
        raise TypeError("ROI must be GeoDataFrame, GeoSeries, or shapely (Multi)Polygon")

    # define bounding box
    minx, miny, maxx, maxy = roi_geom.bounds

    # generate polygons within bounding box
    polygons = []
    attempts = 0
    max_attempts = n * 100

    while len(polygons) < n and attempts < max_attempts:
        attempts += 1

        rand_x = random.uniform(minx, maxx)
        rand_y = random.uniform(miny, maxy)
        pt = Point(rand_x, rand_y)

        if not roi_geom.contains(pt):
            continue

        # convert area to edge length in degrees
        deg_lat = np.sqrt(area_m2) / 111320
        deg_lon = np.sqrt(area_m2) / (111320 * np.cos(np.radians(rand_y)))

        half_lon = deg_lon / 2
        half_lat = deg_lat / 2
        square   = Polygon([
            (rand_x - half_lon, rand_y - half_lat),
            (rand_x + half_lon, rand_y - half_lat),
            (rand_x + half_lon, rand_y + half_lat),
            (rand_x - half_lon, rand_y + half_lat)
        ])

        if roi_geom.intersects(square) and all(not square.intersects(s) for s in polygons):
            polygons.append(square)

    if not polygons:
        raise RuntimeError("No polygons could be created within ROI bounds.")

    gdf = gpd.GeoDataFrame({'geometry': polygons}, crs="EPSG:4326")
    gdf['area_m2'] = area_m2

    return gdf

# ---------------------------------------------------------
# create random polygons of a specified area and vertices within an ROI
# ---------------------------------------------------------
def create_area_polygons(roi, n, area_m2, n_vertices=6, seed=None):
    """
    Create n random polygons with a specified area within the ROI.

    Inputs:
    roi : Shapely Polygon or MultiPolygon (EPSG:4326)
    n : Number of polygons (int)
    area_m2 : Area of each polygon in square metres (float)
    n_vertices : Number of vertices for each polygon (int)
    seed : Random seed for reproducibility (int)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if isinstance(roi, (gpd.GeoDataFrame, gpd.GeoSeries)):
        if roi.crs is None or roi.crs.to_string() != "EPSG:4326":
            raise ValueError("ROI must have CRS EPSG:4326")
        roi_geom = unary_union(roi.geometry)
    elif isinstance(roi, (Polygon, MultiPolygon)):
        roi_geom = roi
    else:
        raise TypeError("ROI must be GeoDataFrame, GeoSeries, or shapely (Multi)Polygon")

    minx, miny, maxx, maxy = roi_geom.bounds

    def make_random_convex_polygon(cx, cy, area_m2, n_vertices):
        r_m = np.sqrt(area_m2 / np.pi)
        angles = np.sort(np.random.uniform(0, 2 * np.pi, n_vertices))
        radii = np.random.uniform(0.7 * r_m, 1.3 * r_m, n_vertices)
        xs_m = radii * np.cos(angles)
        ys_m = radii * np.sin(angles)
        raw_poly = Polygon(zip(xs_m, ys_m)).convex_hull
        actual_area = raw_poly.area
        if actual_area == 0:
            return None
        scale = np.sqrt(area_m2 / actual_area)
        xs_m *= scale
        ys_m *= scale
        deg_per_m_lat = 1 / 111320
        deg_per_m_lon = 1 / (111320 * np.cos(np.radians(cy)))
        coords = [
            (cx + x * deg_per_m_lon, cy + y * deg_per_m_lat)
            for x, y in zip(xs_m, ys_m)
        ]
        return Polygon(coords).convex_hull

    polygons = []
    attempts = 0
    max_attempts = n * 500 

    while len(polygons) < n and attempts < max_attempts:
        attempts += 1

        rand_x = random.uniform(minx, maxx)
        rand_y = random.uniform(miny, maxy)
        pt = Point(rand_x, rand_y)

        # check centre point is inside ROI first 
        if not roi_geom.contains(pt):
            continue

        poly = make_random_convex_polygon(rand_x, rand_y, area_m2, n_vertices)

        if poly is None or not poly.is_valid:
            continue

        # clip polygon to ROI instead of requiring full containment
        clipped = poly.intersection(roi_geom)

        if clipped.is_empty or not isinstance(clipped, (Polygon, MultiPolygon)):
            continue

        # ensure clipped area isn't too much smaller than intended (>80% retained)
        clipped_area_m2 = clipped.area * (111320 ** 2)
        if clipped_area_m2 < 0.8 * area_m2:
            continue

        if all(not clipped.intersects(s) for s in polygons):
            polygons.append(clipped)

    if not polygons:
        raise RuntimeError(
            f"No polygons could be created within ROI bounds after {max_attempts} attempts. "
            f"Try a smaller area_m2, fewer polygons, or allowing overlap."
        )

    return gpd.GeoDataFrame({'geometry': polygons}, crs="EPSG:4326")

# ---------------------------------------------------------
# created weighted square polygons
# ---------------------------------------------------------
def create_weighted_square_polygons(roi, n, area_m2, roads_gdf, road_buffer_m, forest_cover_thresh, seed=None):
    """
    Create n non-overlapping square polygons within the ROI, weighted so
    candidate centres are more likely to fall near roads and less likely
    to fall in dense forest.

    Inputs:
    roi : GeoDataFrame, GeoSeries, or shapely (Multi)Polygon — EPSG:4326
    n : number of squares to return
    area_m2 : area of each square in square metres
    roads_gdf : GeoDataFrame of road linestrings — any CRS (reprojected internally)
    road_buffer_m : metres within which a candidate centre gets a road proximity bonus
    forest_cover_thresh : Hansen treecover2000 threshold (0-100); pixels above this are treated as forest and downweighted
    seed : random seed for reproducibility
    """

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # ROI
    if isinstance(roi, (gpd.GeoDataFrame, gpd.GeoSeries)):
        if roi.crs is None or roi.crs.to_string() != "EPSG:4326":
            raise ValueError("ROI must have CRS EPSG:4326")
        roi_geom = unary_union(roi.geometry)
    elif isinstance(roi, (Polygon, MultiPolygon)):
        roi_geom = roi
    else:
        raise TypeError("ROI must be GeoDataFrame, GeoSeries, or shapely (Multi)Polygon")

    minx, miny, maxx, maxy = roi_geom.bounds

    # road proximity --------------------------------------------
    # reproject roads to metres, buffer, reproject back to 4326
    roads_proj = roads_gdf.to_crs(epsg=3857)
    road_buffer = roads_proj.buffer(road_buffer_m)
    road_union = unary_union(
        gpd.GeoSeries(road_buffer, crs=3857).to_crs(4326).values
    )

    # Hansen forest cover ---------------------------------------
    # returns a set of (lon, lat) points flagged as forest
    roi_ee   = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    hansen   = (ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
                  .select('treecover2000')
                  .gt(forest_cover_thresh)          # 1 = forest, 0 = not
                  .selfMask())

    forest_pts_fc = hansen.sample(
        region=roi_ee,
        scale=5000,                          # sample at 5km to get a manageable number of points while still capturing broad forest patterns
        geometries=True,
        seed=seed or 42
    )
    forest_pts = [
        Point(f['geometry']['coordinates'])
        for f in forest_pts_fc.getInfo()['features']
    ]
    forest_union = unary_union([p.buffer(0.045) for p in forest_pts]) # ~5 km buffer in degrees (1 degree ~ 111km)

    # weighted sampling: generate candidates and score based on proximity to roads and forest cover -----------------------------
    def weight(pt):
        """
        Score a candidate centre point (shapely Point, EPSG:4326).
        Returns a positive float; higher = more likely to be kept.
        """
        near_road = road_union.contains(pt)          # bool
        in_forest = forest_union.contains(pt)        # bool
        
        score = (2.0 if near_road else 1.0) * (0.1 if in_forest else 1.0) # score = road bonus x forest penalty OR we could use normalized weights like 0.7 and 0.3 ?
        return score

    # half-edge lengths in degrees (recomputed per candidate for lat accuracy)
    def make_square(cx, cy):
        deg_lat = np.sqrt(area_m2) / 111320 # 1 degree latitude ~ 111.32 km because area is in m2, we convert to km2 and then to degrees
        deg_lon = np.sqrt(area_m2) / (111320 * np.cos(np.radians(cy))) # around the pole, degrees of longitude get smaller so we adjust by cos(latitude) to maintain the same area in m2
        return Polygon([
            (cx - deg_lon/2, cy - deg_lat/2),
            (cx + deg_lon/2, cy - deg_lat/2),
            (cx + deg_lon/2, cy + deg_lat/2),
            (cx - deg_lon/2, cy + deg_lat/2),
        ])

    polygons = []
    attempts = 0
    max_attempts = n * 200

    while len(polygons) < n and attempts < max_attempts:
        attempts += 1

        cx = random.uniform(minx, maxx)
        cy = random.uniform(miny, maxy)
        pt = Point(cx, cy)

        if not roi_geom.contains(pt):
            continue

        # probabilistic acceptance based on weight
        w = weight(pt)
        if random.random() > w / 2.0:          # max possible weight is 2.0 based on current scoring. if weight = 2 then w/2 = 1 so that polygon is accepted
            continue

        sq = make_square(cx, cy)

        if not roi_geom.intersects(sq): # reject polygon if outside ROI
            continue
        if any(sq.intersects(s) for s in polygons):
            continue

        polygons.append(sq)

    if not polygons:
        raise RuntimeError(
            f"Only {len(polygons)}/{n} polygons created after {max_attempts} attempts. "
            "Try reducing n, increasing road_buffer_m, or lowering forest_cover_thresh."
        )

    gdf = gpd.GeoDataFrame({'geometry': polygons}, crs="EPSG:4326")
    gdf['area_m2']  = area_m2
    gdf['near_road'] = gdf.geometry.apply(lambda g: road_union.contains(g.centroid))
    gdf['in_forest'] = gdf.geometry.apply(lambda g: forest_union.contains(g.centroid))
    return gdf


# ---------------------------------------------------------
# use s2cloudless probability layer to mask clouds in Sentinel-2 imagery
# ---------------------------------------------------------
def mask_s2_clouds_s2cloudless(image, cloud_prob_thresh=40):
    """
    Mask clouds in a Sentinel-2 SR image using the s2cloudless probability band.

    Expects the input image to already contain a 'probability' band from
    COPERNICUS/S2_CLOUD_PROBABILITY (0-100). Pixels with probability greater
    than or equal to cloud_prob_thresh are masked.
    """
    qa = image.select('QA60')
    cloud_bit_mask = 1 << 10 # bit 10 = 1024 flags opaque clouds
    cirrus_bit_mask = 1 << 11 # bit 11 = 2048 flags cirrus clouds
    qa_mask = (qa.bitwiseAnd(cloud_bit_mask).eq(0)
                 .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0)))

    cloud_prob = image.select('probability')
    prob_mask = cloud_prob.lt(cloud_prob_thresh)

    # Keep reflectance scaling consistent with the existing pipeline.
    scaled = image.divide(10000)
    return scaled.updateMask(qa_mask).updateMask(prob_mask)


def build_s2_sr_s2cloudless_collection(roi, start_date, end_date, cloud_thresh):
    """
    Build Sentinel-2 SR collection with an added s2cloudless 'probability' band.
    """
    s2_sr = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
               .filterDate(start_date, end_date)
               .filterBounds(roi)
               .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_thresh)))

    s2_cloudless = (ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
                      .filterDate(start_date, end_date)
                      .filterBounds(roi))

    joined = ee.Join.saveFirst('cloud_prob').apply(
        primary=s2_sr,
        secondary=s2_cloudless,
        condition=ee.Filter.equals(
            leftField='system:index',
            rightField='system:index'
        )
    )

    def add_prob_band(img):
        prob = ee.Image(img.get('cloud_prob')).select('probability')
        return ee.Image(img).addBands(prob)

    return ee.ImageCollection(joined).map(add_prob_band)



# ---------------------------------------------------------
# mask clouds in Sentinel-2 using QA60 band (source: GEE) + Tillman's cloud scoring algorithm (DROP - USE S2CLOUDLESS PROBABILITY LAYER)
# ---------------------------------------------------------
def rescale(img, exp, thresholds):
    """
    Linearly rescale an image expression to [0, 1] between two thresholds.
    Values below thresholds[0] map to 0; values above thresholds[1] map to 1.
    """
    return img.expression(exp) \
              .subtract(thresholds[0]) \
              .divide(thresholds[1] - thresholds[0]) \
              .clamp(0, 1)

def mask_s2_clouds(image):
    """
    Masks clouds in a Sentinel-2 image using two complementary methods:
      1. QA60 band  — fast coarse mask for obvious clouds and cirrus
      2. Cloud score — multi-band brightness/moisture/snow index for
                       residual cloud pixels missed by QA60
    Cloud score threshold of 30 (out of 100) is a reasonable default;
    lower it (e.g. 20) to mask more aggressively, raise it (e.g. 40)
    to retain more pixels in persistently cloudy regions.
    """
    CLOUD_SCORE_THRESHOLD = 30

    # 1. QA60 coarse mask --------------------------------
    qa = image.select('QA60')
    cloud_bit_mask = 1 << 10 # bit 10 flags opaque clouds
    cirrus_bit_mask = 1 << 11 # bit 11 flags cirrus clouds
    qa_mask = (qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))) # checks that both bits are 0 (i.e. not flagged as cloud or cirrus)

    # rescale to surface reflectance before computing cloud score
    img = image.divide(10000) # rescaling to surface reflectance (0-1) because sentinel-2 surface reflectance products are scaled by 10000; this ensures the cloud scoring thresholds are calibrated correctly. if we forget to rescale, the brightness thresholds would be off by a factor of 10000 and essentially no pixels would be flagged as clouds based on brightness.

    # 2. Cloud score --------------------------------------
    score = ee.Image(1.0) # starts at 1 (i.e. fully clear) and is reduced towards 0 for cloud-like pixels based on the following criteria:

    # bright in blue and cirrus
    score = score.min(rescale(img, 'b("B2")',              [0.1, 0.5]))   # blue
    score = score.min(rescale(img, 'b("B1")',              [0.1, 0.3]))   # coastal aerosol

    # bright in all visible bands
    score = score.min(rescale(img, 'b("B4") + b("B3") + b("B2")', [0.2, 0.8]))

    # clouds are moist (low NDMI)
    ndmi  = img.normalizedDifference(['B8', 'B11'])
    score = score.min(rescale(ndmi, 'b(0)', [-0.1, 0.1]))

    # but not snow (high NDSI would indicate snow, not cloud)
    ndsi  = img.normalizedDifference(['B3', 'B11'])
    score = score.min(rescale(ndsi, 'b(0)', [0.8, 0.6]))

    cloud_score_mask = score.multiply(100).lt(CLOUD_SCORE_THRESHOLD) # score is scaled to 0–100 and pixels below 30 are kept i.e. meaning only pixels where the cumulative evidence of cloudiness is weak enough are retained

    # combine both mask
    return img.updateMask(qa_mask).updateMask(cloud_score_mask)

# ---------------------------------------------------------
# mask Sentinel imagery based on a feature shapefile
# ---------------------------------------------------------
def mask_feature(image, feature):
    """
    Mask imagery based on a feature shapefile.

    image: GEE ImageCollection
    feature: feature file (GeoPandas)
    """
    # value error if not gpd
    if not isinstance(feature, gpd.GeoDataFrame):
        raise ValueError("Feature must be a GeoDataFrame")

    # convert to EE FeatureCollection
    feature_ee = geemap.gdf_to_ee(feature)
    
    # mask (value 1 inside feature, value 0 outside; then feature_mask.Not() to invert so that feature area is masked)
    feature_mask = ee.Image.constant(1).clip(feature_ee).unmask(0)
    masked_img = image.updateMask(feature_mask.Not())    
    
    return masked_img

# ---------------------------------------------------------
# mask Sentinel imagery based on multiple feature shapefiles
# ---------------------------------------------------------
def mask_selected_features(image, features): 
    """
    Mask image based on selected features.

    image: GEE ImageCollection
    features: list of feature files (GeoPandas)
    """
    
    for feature in features:
        image = mask_feature(image, feature)
    return image

# ---------------------------------------------------------
# add buffer around a feature (e.g. to mask a wider area around roads or waterbodies)
# ---------------------------------------------------------
def add_buffer(geometry, buffer_distance):
    """
    Add a buffer around a feature.

    geometry: GeoDataFrame
    buffer_distance: distance in meters
    """
    # if geometry invalid, print error
    if geometry.is_empty.any():
        raise ValueError("Geometry is empty. Cannot add buffer.")
    
    # if geometry not geodataframe, print error
    if not isinstance(geometry, gpd.GeoDataFrame):
        raise ValueError("Geometry must be a GeoDataFrame.")
    
    # project to Web Mercator (meters)
    projected = geometry.to_crs(epsg=3857)  
    buffered = projected.buffer(buffer_distance)
    # reproject back to original CRS
    buffered = gpd.GeoSeries(buffered, crs=projected.crs).to_crs(geometry.crs) #buffered.to_crs(geometry.crs)
    buffered_gdf = gpd.GeoDataFrame(geometry=buffered, crs=geometry.crs)
    return buffered_gdf

# ---------------------------------------------------------
# compute NDVI AND NDWI and add as bands to the image
# median() runs across all valid (unmasked) observations of that pixel across the 6-week window: 
# if a pixel is cloudy in one image but clear in another, the cloudy value will be masked out and won't contribute to the median, so the clear value will be retained in the composite. If a pixel is cloudy in all images within the window, then all observations will be masked out and the resulting composite pixel will also be masked (i.e. no value).
# ---------------------------------------------------------
def add_indices(image):
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndwi = image.normalizedDifference(['B3', 'B8']).rename('NDWI')
    return image.addBands([ndvi, ndwi])

# ---------------------------------------------------------
# build 8 six-week periods for a given year
# ---------------------------------------------------------
def get_6week_periods(year):
    """
    Generate 8 six-week periods for a given year.
    Returns list of (start_date, end_date) strings.
    """
    # check if year is valid
    current_year = datetime.date.today().year
    if year < 2015 or year > current_year:
        raise ValueError(f"Year must be an integer between 2015 and {current_year}. "
                        f"Sentinel-2 data is available from 2015 onwards.")

    periods = []
    start   = datetime.date(year, 1, 1)
    
    for _ in range(8):
        end = start + datetime.timedelta(weeks=6)
        # cap last period at end of year
        if end > datetime.date(year, 12, 31):
            end = datetime.date(year, 12, 31)
        periods.append((start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d')))
        start = end
    
    return periods

# ---------------------------------------------------------
# add lat/lon as bands to the composite 
# ---------------------------------------------------------
def add_lat_lon(composite):
    coords = ee.Image.pixelLonLat()
    return composite.addBands(coords) 

# ---------------------------------------------------------
# add climate features 
# ---------------------------------------------------------
def add_climate_features(composite, roi, year, sources):
    """
    Add climate features (rainfall and temperature) to the composite for a given year and ROI.

    sources : tuple/list of any combination of 'chirps', 'era5', 'terraclimate', or None to skip.
        - None           : No climate bands added; composite returned unchanged.
        - 'chirps'       : Rainfall from CHIRPS daily data.
                           Adds bands: rainfall_p{i}
        - 'era5'         : Temperature from ERA5 monthly aggregated data.
                           Adds bands: temp_p{i}
        - 'terraclimate' : Precipitation and min/max temperature from TerraClimate monthly.
                           Adds bands: tc_rainfall_p{i}, tmax_p{i}, tmin_p{i}

    Default ['chirps', 'era5'] matches the original behaviour.
    """

    if sources is None:
        return composite

    valid = {'chirps', 'era5', 'terraclimate'}
    unknown = set(sources) - valid
    if unknown:
        raise ValueError(f"Unknown source(s) {unknown}. Valid options: {valid}")

    if 'chirps' in sources and 'terraclimate' in sources:
        print("Warning: both CHIRPS and TerraClimate selected - rainfall bands will be correlated.")

    if 'era5' in sources and 'terraclimate' in sources:
        print("Warning: both ERA5 and TerraClimate selected - temperature bands will be correlated.")

    if 'terraclimate' in sources:
        tc_size = (ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE")
                     .filterDate(f'{year}-01-01', f'{year + 1}-01-01')
                     .size().getInfo())
        if tc_size == 0:
            raise ValueError(
                f"TerraClimate has no data for {year}. "
                f"Please choose a different climate source."
            )

    periods = get_6week_periods(year)
    bands = []

    for i, (start, end) in enumerate(periods):
        if 'chirps' in sources:
            rainfall = (ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
                          .filterDate(start, end)
                          .filterBounds(roi)
                          .mean()
                          .rename(f'rainfall_p{i+1}'))
            bands.append(rainfall)

        if 'era5' in sources:
            temp = (ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                      .filterDate(start, end)
                      .filterBounds(roi)
                      .select('temperature_2m')
                      .mean()
                      .subtract(273.15)
                      .rename(f'temp_p{i+1}'))
            bands.append(temp)

        if 'terraclimate' in sources:
            tc = (ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE")
                    .filterDate(start, end)
                    .filterBounds(roi)
                    .mean())
            bands.append(tc.select('pr').rename(f'tc_rainfall_p{i+1}'))
            bands.append(tc.select('tmmx').multiply(0.1).rename(f'tc_tmax_p{i+1}'))
            bands.append(tc.select('tmmn').multiply(0.1).rename(f'tc_tmin_p{i+1}'))

    return composite.addBands(bands)

# ---------------------------------------------------------
# build time series composite for a given year and ROI, with optional masking of features
# ---------------------------------------------------------
def get_band_composite(roi, start_date, end_date, clouds):
    """
    Get median composite for NDVI, NDWI, B4, B12 for a given time period.
    Returns a masked empty image if no imagery is available. 
    Implements a fallback strategy with multiple cloud cover thresholds to maximize the chances of getting valid pixels, especially in persistently cloudy regions or years.
    """

    BANDS = ['NDVI', 'NDWI', 'B4', 'B12']
    
    empty = (ee.Image.constant([0, 0, 0, 0])
               .rename(BANDS)
               .updateMask(ee.Image.constant(0)))

    def make_collection(cloud_thresh):
        return (build_s2_sr_s2cloudless_collection(roi, start_date, end_date, cloud_thresh)
                  .map(mask_s2_clouds_s2cloudless)
                  .map(add_indices))

    # create three collections with different cloud cover thresholds to use as fallbacks in case the strictest collection is empty (e.g. due to persistent cloud cover in that year or region)
    # without these, we might end up with no valid pixels for a given period, which would result in an empty composite and no training data for that time step. 
    # By having multiple thresholds, we increase the chances of getting at least some valid pixels, even if it means accepting slightly cloudier images as a last resort.
    strict = make_collection(clouds)       # e.g. 20%
    relaxed = make_collection(50)          # fallback 1
    lenient = make_collection(80)          # fallback 2

    def to_composite(col):
        return col.median().select(BANDS).clip(roi)

    composite = ee.Algorithms.If(
        strict.size().gt(0),   to_composite(strict),
    ee.Algorithms.If(
        relaxed.size().gt(0),  to_composite(relaxed),
    ee.Algorithms.If(
        lenient.size().gt(0),  to_composite(lenient),
        empty                 
    )))

    return ee.Image(composite)

# ---------------------------------------------------------
# build training time series for drawn polygons, with optional masking of features
# ---------------------------------------------------------
TRAIN_BANDS  = ['NDVI', 'NDWI', 'B4', 'B12']

def build_training_timeseries(drawn_polygons, clouds, scale, use_embeddings, mask_features=None, roi=None, batch_size=500, climate_sources=None):
    """
    For each polygon, extract 8 six-week composites of NDVI, NDWI, B4, B12
    from the year the polygon was drawn for, with optional satellite embeddings.

    Inputs:
    drawn_polygons : GeoDataFrame with 'field', 'year' and 'poly_id' columns
    clouds : max cloud cover percentage
    use_embeddings : bool, whether to include satellite embeddings as additional features
    mask_features : list of GeoDataFrames to mask out (e.g. roads, waterbodies) or None to skip masking
    batch_size : number of polygons per sampleRegions call (reduces GEE API payload size)
    """
    all_samples = []

    # convert mask features to EE once, outside the year loop
    mask_ee = None
    if mask_features:
        combined = gpd.GeoDataFrame(
            pd.concat(mask_features, ignore_index=True),
            crs=mask_features[0].crs
        )
        mask_fc = geemap.gdf_to_ee(combined)
        mask_ee = ee.Image.constant(1).clip(mask_fc).unmask(0).Not() # mask_ee is 1 where we KEEP pixels, 0 where we mask them out

    for year in drawn_polygons['year'].unique():
        print(f'Processing year {year}...')

        year_polygons = drawn_polygons[drawn_polygons['year'] == year]

        # use bounding box for composite building to avoid sending large polygon payloads to GEE
        bounds = year_polygons.total_bounds  # [minx, miny, maxx, maxy]
        year_bbox_ee = ee.Geometry.Rectangle([bounds[0], bounds[1], bounds[2], bounds[3]])

        # build 8 period time series composite
        periods = get_6week_periods(year)
        bands = []

        for i, (start, end) in enumerate(periods):
            period_composite = get_band_composite(year_bbox_ee, start, end, clouds)

            if mask_ee is not None:
                period_composite = period_composite.updateMask(mask_ee)

            renamed = period_composite.rename(
                [f'{b.lower()}_{i+1}' for b in TRAIN_BANDS]
            )
            bands.append(renamed)
            print(f'Built composite: {start} to {end} → {[f"{b.lower()}_{i+1}" for b in TRAIN_BANDS]}')

        composite = ee.Image.cat(bands)

        # count valid periods BEFORE unmask fills nulls with 0
        # here .mask() returns the actual GEE mask band - 1 where the pixel had a real observation, 0 where it was masked by mask_s2_clouds, without any ambiguity about whether 0 is bare soil (ndvi 0) or missing data (cloudy).
        valid_count = ee.Image.cat([
            ee.Image(bands[i]).select([f'ndvi_{i+1}']).mask() for i in range(len(bands))
        ]).reduce(ee.Reducer.sum()).unmask(0).rename('valid_period_count')

        composite = composite.unmask(0).addBands(valid_count)  # unmask first, then add count

        # optionally add embeddings
        if use_embeddings:
            print(f'Adding satellite embeddings for {year}...')
            embeddings = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL") \
                .filterDate(f'{year}-01-01', f'{year}-12-31') \
                .filterBounds(year_bbox_ee) \
                .mean() \
                .unmask(0)

            composite = ee.Image.cat([composite, embeddings])

        composite = add_lat_lon(composite)

        if roi is not None:
            composite = add_climate_features(composite, roi, year, sources=climate_sources)

        # sample pixels in batches to avoid GEE API payload limits with large polygon sets
        base_props = ['field', 'year', 'poly_id']
        extra_props = [c for c in ['fold'] if c in drawn_polygons.columns]
        sample_props = base_props + extra_props

        n_batches = (len(year_polygons) + batch_size - 1) // batch_size
        for b in range(n_batches):
            batch = year_polygons.iloc[b * batch_size:(b + 1) * batch_size]
            batch_ee = geemap.gdf_to_ee(batch)

            if n_batches > 1:
                print(f'  Sampling batch {b+1}/{n_batches} ({len(batch)} polygons)...')

            samples = composite.sampleRegions(
                collection=batch_ee,
                properties=sample_props,
                scale=scale,
                geometries=True,
                tileScale=16
            )
            all_samples.append(samples)

    if not all_samples:
        raise RuntimeError("No training samples were generated. Check your drawn_polygons year column.")

    training_data = ee.FeatureCollection(all_samples).flatten() # merge samples from all years into one collection

    return training_data

# ---------------------------------------------------------
# build prediction composite for a given year, with optional satellite embeddings and masking of features
# ---------------------------------------------------------
def build_prediction_composite(roi, year, clouds, use_embeddings, mask_features=None, climate_sources=None):
    """
    Build prediction composite for a given year.
    Includes time series bands and optionally satellite embeddings.
    """
    periods = get_6week_periods(year)
    bands   = []

    for i, (start, end) in enumerate(periods):
        period_composite = get_band_composite(roi, start, end, clouds)
        renamed = period_composite.rename(
            [f'{b.lower()}_{i+1}' for b in TRAIN_BANDS]
        )
        bands.append(renamed)

    # composite = ee.Image.cat(bands).unmask(0).clip(roi)  # adding unmask(0) to ensure that areas with no data get a value of 0 rather than being masked out, which allows us to sample other features like embeddings or climate data for those areas without losing the pixel entirely from the training set
    composite = ee.Image.cat(bands)

    # count valid periods BEFORE unmask fills nulls with 0 (using mask() directly - returns 1 if the pixel is valid (unmasked) and 0 if it's masked, 
    # so summing these across the 8 periods gives us a count of how many periods have valid data for that pixel. This is more efficient than checking each band for non-zero values, especially since we know that valid pixels will have meaningful NDVI values while masked pixels will be 0 after unmasking.)
    valid_count = ee.Image.cat([
        ee.Image(bands[i]).select([f'ndvi_{i+1}']).mask() for i in range(len(bands))
    ]).reduce(ee.Reducer.sum()).unmask(0).rename('valid_period_count')


    composite = composite.unmask(0).addBands(valid_count)  # unmask first, then add count

    # re-mask features after zero-fill so they're excluded from prediction
    if mask_features:
        combined = gpd.GeoDataFrame(
            pd.concat(mask_features, ignore_index=True),
            crs=mask_features[0].crs
        )
        mask_fc = geemap.gdf_to_ee(combined)
        mask_ee = ee.Image.constant(1).clip(mask_fc).unmask(0).Not()
        composite = composite.updateMask(mask_ee)

    if use_embeddings:
        print(f'Adding satellite embeddings for {year}...')
        embeddings = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL") \
            .filterDate(f'{year}-01-01', f'{year}-12-31') \
            .filterBounds(roi) \
            .mean() \
            .unmask(0) \
            .clip(roi.geometry())
        composite = ee.Image.cat([composite, embeddings])

    composite = add_lat_lon(composite) 

    composite = add_climate_features(composite, roi, year, sources=climate_sources)

    return composite

# ---------------------------------------------------------
# export classified test data to Drive and compute confusion matrix locally
# ---------------------------------------------------------
def export_and_evaluate(test_fc, classifier, class_property, region, year,
                        gee_project, drive_folder='EarthEngineExports'):
    """
    Exports classified test data to Drive as CSV, then reads it back locally
    to compute the confusion matrix. Avoids synchronous getInfo() memory limits
    entirely by using GEE's batch export pipeline instead.
    """
    classified = test_fc.classify(classifier).select([class_property, 'classification'])

    task = ee.batch.Export.table.toDrive(
        collection=classified,
        description=f'eval_{region}_{year}',
        folder=drive_folder,
        fileNamePrefix=f'eval_{region}_{year}',
        fileFormat='CSV',
        selectors=[class_property, 'classification']
    )
    task.start()
    print(f'Started export task: eval_{region}_{year}')

    # monitor
    while task.active():
        status = task.status()
        print(f"  {status['state']}")
        if status['state'] in ('COMPLETED', 'FAILED', 'CANCELLED'):
            break
        time.sleep(30)

    final_status = task.status()
    if final_status['state'] != 'COMPLETED':
        raise RuntimeError(f"Export failed: {final_status.get('error_message')}")

    print('Export completed — download the CSV from Drive to compute confusion matrix')
    return final_status

# ---------------------------------------------------------
# export classified image
# ---------------------------------------------------------
def export_classified(classified, roi_ee, grid_size_km, export_scale, region, year, gee_project,
                      method='nn', classified_asset_id=None):
    """
    Export classified image to GEE Assets.

    classified    : GEE classified image
    roi_ee        : GEE FeatureCollection of the ROI
    grid_size_km  : size of each grid tile in km (used for tiled methods only)
    export_scale  : export resolution in metres (used for all methods except origres)
    region       : region name string for file naming
    year          : year int for file naming
    gee_project   : GEE project id
    method        : one of
                      'gee_asset'GEE Asset, no tiling, NN resampling to export_scale
                      'origres'  tiled GEE Assets at native 10 m resolution
                      'nn'       tiled GEE Assets at export_scale, nearest-neighbour
                      'mode'     tiled GEE Assets at export_scale, majority-class aggregation
                      'max'      tiled GEE Assets at export_scale, max-class aggregation
    classified_asset_id : optional full asset id to use when method='gee_asset'
    """
    valid = ('gee_asset', 'origres', 'nn', 'mode', 'max')
    if method not in valid:
        raise ValueError(f"method must be one of {valid}, got '{method}'")

    # gee_asset: one asset, no tiling ───────────────────────────────────────────
    if method == 'gee_asset':
        asset_id = classified_asset_id or f'projects/{gee_project}/assets/classified_{region}_{year}'
        try:
            ee.data.deleteAsset(asset_id)
            print(f'Deleted existing asset: {asset_id}')
        except Exception:
            pass

        task = ee.batch.Export.image.toAsset(
            image=classified.toInt(),
            description=f'classified_{region}_{year}',
            assetId=asset_id,
            region=roi_ee.geometry(),
            scale=export_scale,
            crs='EPSG:4326',
            maxPixels=1e13
        )
        task.start()
        print(f'Started asset export: {asset_id}')
        return [(0, task)]

    # tiled methods: one asset per tile ──────────────────────────────────────
    grid_size_m = grid_size_km * 1000
    grid = roi_ee.geometry().coveringGrid('EPSG:4326', grid_size_m)
    grid_clipped = grid.filterBounds(roi_ee.geometry())
    tiles = grid_clipped.toList(grid_clipped.size())
    n_tiles = tiles.size().getInfo()

    # delete all existing tile assets for this region/year before starting
    prefix = f'classified_{region}_{year}_tile'
    existing_assets = ee.data.listAssets({'parent': f'projects/{gee_project}/assets'})
    old_tiles = [
        a['name'] for a in existing_assets['assets']
        if a['name'].split('/')[-1].startswith(prefix)
    ]
    if old_tiles:
        print(f'Deleting {len(old_tiles)} existing tile asset(s) from previous run...')
        for asset_name in old_tiles:
            try:
                ee.data.deleteAsset(asset_name)
            except Exception as e:
                print(f'  Could not delete {asset_name}: {e}')

    out_scale = 10 if method == 'origres' else export_scale
    print(f'Exporting {n_tiles} tile assets | method={method} | scale={out_scale}m...')

    tasks = []
    for i in range(n_tiles):
        tile = ee.Feature(tiles.get(i))
        tile_region = tile.geometry().intersection(roi_ee.geometry(), maxError=1)

        if method == 'origres':
            img = classified.clip(tile_region).toInt()
            scale = 10

        elif method == 'nn':
            img = classified.clip(tile_region).toInt()
            scale = export_scale

        elif method == 'mode':
            img = (classified
                   .clip(tile_region)
                   .setDefaultProjection(crs='EPSG:4326', scale=10)
                   .reduceResolution(ee.Reducer.mode(), maxPixels=1024)
                   .toInt())
            scale = export_scale

        elif method == 'max':
            img = (classified
                   .clip(tile_region)
                   .setDefaultProjection(crs='EPSG:4326', scale=10)
                   .reduceResolution(ee.Reducer.max(), maxPixels=1024)
                   .toInt())
            scale = export_scale

        asset_id = f'projects/{gee_project}/assets/classified_{region}_{year}_tile{i}'

        task = ee.batch.Export.image.toAsset(
            image=img,
            description=f'classified_{region}_{year}_tile{i}',
            assetId=asset_id,
            region=tile_region,
            scale=scale,
            crs='EPSG:4326',
            maxPixels=1e13
        )
        task.start()
        tasks.append((i, task))
        print(f'  Started tile {i+1}/{n_tiles}: {asset_id}')

    return tasks