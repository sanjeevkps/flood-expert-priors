/*
  STEP 3: two small tasks.
    district_mask        : marks the land inside your three districts. This
                           repairs the label maps you already exported, so you
                           do NOT need to export them again.
    optical_check        : a CSV that compares each radar label with open water
                           seen by Sentinel-2 within 3 days, clear sky only.

  WHERE TO RUN: https://code.earthengine.google.com  (new script, paste, Run,
  then start BOTH tasks in the Tasks tab)

  Limits of the check: water can drain between the two images, and optical
  images also see wet rice fields as water. It tests "is it water?", not
  "is it a river flood?".
*/

var EVENTS = ['2017-08-25', '2019-07-10', '2020-07-16', '2020-09-26',
  '2021-08-28', '2022-10-10', '2024-07-07', '2024-07-19', '2024-09-29'];
var ORBIT = 158;
var MAX_DAYS_APART = 3;
var CLEAR_SCORE = 0.6;             // Cloud Score+: higher = stricter
var WATER_MNDWI = 0;               // above this = open water

// Same starting thresholds as step 1. Change them only after the visual check.
var FLOOD_VV_MAX = -15;
var FLOOD_DROP_MAX = -3;
var DRY_DROP_MIN = -1.5;
var MAX_HAND = 20;
var FOLDER = 'ghaghara_rapti';

// ---------------- STUDY AREA ----------------
var towns = ee.Geometry.MultiPoint([
  [83.3732, 26.7606], [83.5670, 27.1466], [83.0900, 27.2800]
]);
var districts = ee.FeatureCollection('FAO/GAUL/2015/level2').filterBounds(towns);
var aoi = districts.geometry();

// ---------------- RADAR ----------------
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.eq('relativeOrbitNumber_start', ORBIT))
  .select('VV')
  .map(function (im) {
    return im.set('day', im.date().format('YYYY-MM-dd'));
  });

var drySmooth = s1.filterDate('2017-01-01', '2026-01-01')
  .filter(ee.Filter.calendarRange(3, 5, 'month'))
  .median()
  .focalMedian(30, 'circle', 'meters');

var permanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('seasonality').unmask(0).gte(10);
var lowLand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').lte(MAX_HAND);
var usable = permanentWater.not().and(lowLand);

function radarOn(day) {
  return s1.filter(ee.Filter.eq('day', day)).mosaic();
}

function makeLabel(day) {
  var wetSmooth = radarOn(day).focalMedian(30, 'circle', 'meters');
  var drop = wetSmooth.subtract(drySmooth);
  var flooded = wetSmooth.lt(FLOOD_VV_MAX).and(drop.lt(FLOOD_DROP_MAX));
  var seenDry = drop.gt(DRY_DROP_MIN).and(wetSmooth.gte(FLOOD_VV_MAX));
  return ee.Image(2)
    .where(seenDry, 0)
    .where(flooded, 1)
    .updateMask(drop.mask())
    .updateMask(usable)
    .rename('label')
    .toByte();
}


// ---------------- TASK 1: DISTRICT MASK (1 inside, 0 outside) ----------------
Export.image.toDrive({
  image: ee.Image(1).clip(aoi).unmask(0, false).toByte(),
  description: 'district_mask',
  folder: FOLDER,
  region: aoi,
  scale: 30,
  crs: 'EPSG:32644',
  maxPixels: 1e10
});

// ---------------- TASK 2: OPTICAL CHECK ----------------
var clearScore = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');

function checkEvent(day) {
  var centre = ee.Date(day);
  var s2 = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(centre.advance(-MAX_DAYS_APART, 'day'),
      centre.advance(MAX_DAYS_APART + 1, 'day'));
  // The masked starter image keeps the script running if no image exists.
  var starter = ee.Image(0).toFloat().rename('mndwi').updateMask(0);
  var mndwi = ee.ImageCollection([starter]).merge(
    s2.linkCollection(clearScore, ['cs_cdf']).map(function (im) {
      return im.normalizedDifference(['B3', 'B11']).toFloat().rename('mndwi')
        .updateMask(im.select('cs_cdf').gte(CLEAR_SCORE));
    })).median();
  var water = mndwi.gt(WATER_MNDWI);
  var label = makeLabel(day);
  var km2 = ee.Image.pixelArea().divide(1e6);
  var parts = km2.updateMask(label.eq(1).and(water)).rename('flood_and_water')
    .addBands(km2.updateMask(label.eq(1).and(water.not())).rename('flood_not_water'))
    .addBands(km2.updateMask(label.eq(0).and(water)).rename('dry_but_water'))
    .addBands(km2.updateMask(label.eq(0).and(water.not())).rename('dry_not_water'))
    .addBands(km2.updateMask(label.eq(2).and(water)).rename('uncertain_water'))
    .addBands(km2.updateMask(label.eq(2).and(water.not())).rename('uncertain_not_water'));
  var sums = parts.reduceRegion({
    reducer: ee.Reducer.sum(),
    geometry: aoi,
    scale: 30,
    crs: 'EPSG:32644',
    maxPixels: 1e10,
    tileScale: 4
  });
  return ee.Feature(null, sums).set({day: day, s2_images: s2.size()});
}

Export.table.toDrive({
  collection: ee.FeatureCollection(EVENTS.map(checkEvent)),
  description: 'optical_check',
  folder: FOLDER,
  fileFormat: 'CSV',
  selectors: ['day', 's2_images', 'flood_and_water', 'flood_not_water',
    'dry_but_water', 'dry_not_water', 'uncertain_water', 'uncertain_not_water']
});

print('Ready. Open the Tasks tab and start district_mask and optical_check.');
