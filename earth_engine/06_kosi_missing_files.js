/*
  KOSI, LAST PART: only the files that are still missing.

  WHEN TO RUN : after the monthly quota renews (1 January, about 1:30 pm in
                India), or after upgrading the tier. First cancel every
                unfinished kosi task in the Tasks tab.
  WHERE TO RUN: https://code.earthengine.google.com  (new script, paste, Run,
                then start the tasks in the Tasks tab)

  If one of these files has already arrived in Google Drive, delete its line
  from the list below before you press Run.

  Same rules and thresholds as before. The only change: if no clear optical
  image exists, the optical file is saved as "no data" instead of failing.
*/

// ---------------- WHAT IS STILL MISSING ----------------
var LABELS = [
  ['2020-08-07', 121],
  ['2021-08-23', 85],
  ['2024-08-10', 121]
];
var OPTICAL = [
  '2017-08-20'
];

// ---------------- SETTINGS ----------------

var FLOOD_VV_MAX = -15;            // dB
var FLOOD_DROP_MAX = -3;           // dB below the dry season
var DRY_DROP_MIN = -1.5;           // dB
var MAX_HAND = 20;                 // m above nearest drainage
var MAX_DAYS_APART = 3;            // radar to optical image
var CLEAR_SCORE = 0.6;             // Cloud Score+
var FOLDER = 'kosi';
var CRS = 'EPSG:32645';            // UTM zone 45N (the first basin was 44N)

// ---------------- STUDY AREA ----------------
// Districts are picked by a point inside each one.
var towns = ee.Geometry.MultiPoint([
  [85.897, 26.152],                // Darbhanga
  [86.605, 26.126],                // Supaul
  [86.600, 25.880],                // Saharsa
  [86.790, 25.920],                // Madhepura
  [86.470, 25.500]                 // Khagaria
]);
var districts = ee.FeatureCollection('FAO/GAUL/2015/level2').filterBounds(towns);
var aoi = districts.geometry();
var wider = aoi.buffer(5000, 100).bounds(100);
print('CHECK: must be 5 districts: Darbhanga, Supaul, Saharsa, Madhepura, Khagaria',
  districts.aggregate_array('ADM2_NAME'));
print('CHECK: area in km2 (expect roughly 9000 to 10500)', aoi.area(100).divide(1e6));
Map.centerObject(districts, 9);
Map.addLayer(districts.style({color: 'black', fillColor: '00000000'}), {}, 'Districts');

function exportLayer(image, name, region, noData) {
  Export.image.toDrive({
    image: image.unmask(noData, false),   // false = also outside the districts
    description: name,
    folder: FOLDER,
    region: region,
    scale: 30,
    crs: CRS,
    maxPixels: 1e10,
    formatOptions: {noData: noData}
  });
}

// ---------------- RADAR ----------------
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .select('VV')
  .map(function (im) {
    return im.set({
      day: im.date().format('YYYY-MM-dd'),
      orbit: im.getNumber('relativeOrbitNumber_start')
    });
  });
var dryAll = s1.filterDate('2017-01-01', '2026-01-01')
  .filter(ee.Filter.calendarRange(3, 5, 'month'));
var orbitsWithReference = dryAll.aggregate_array('orbit').distinct();

var permanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('seasonality').unmask(0).gte(10);
var lowLand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').lte(MAX_HAND);
var usable = permanentWater.not().and(lowLand);

function makeLabel(day, orbit) {
  var wet = s1.filter(ee.Filter.eq('day', day))
    .filter(ee.Filter.eq('orbit', orbit)).mosaic()
    .focalMedian(30, 'circle', 'meters');
  var dry = dryAll.filter(ee.Filter.eq('orbit', orbit)).median()
    .focalMedian(30, 'circle', 'meters');
  var drop = wet.subtract(dry);
  var flooded = wet.lt(FLOOD_VV_MAX).and(drop.lt(FLOOD_DROP_MAX));
  var seenDry = drop.gt(DRY_DROP_MIN).and(wet.gte(FLOOD_VV_MAX));
  return ee.Image(2)
    .where(seenDry, 0)
    .where(flooded, 1)
    .updateMask(drop.mask())
    .updateMask(usable)
    .rename('label')
    .toByte()
    .clip(aoi);
}

// ---------------- OPTICAL LAYERS ----------------
// Optical code = 3 x wetness + greenness, 0 to 8; 255 = cloud or no image.
var clearScore = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function opticalClass(day) {
  var centre = ee.Date(day);
  // A fully masked starter image keeps the task alive if no image is found.
  var starter = ee.Image.constant([0, 0]).toFloat().rename(['mndwi', 'ndvi']).updateMask(0);
  var images = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(centre.advance(-MAX_DAYS_APART, 'day'),
      centre.advance(MAX_DAYS_APART + 1, 'day'))
    .linkCollection(clearScore, ['cs_cdf'])
    .map(function (im) {
      return im.normalizedDifference(['B3', 'B11']).rename('mndwi')
        .addBands(im.normalizedDifference(['B8', 'B4']).rename('ndvi')).toFloat()
        .updateMask(im.select('cs_cdf').gte(CLEAR_SCORE));
    });
  print('Optical images near ' + day, images.size());
  var s2 = ee.ImageCollection([starter]).merge(images).median();
  var mndwi = s2.select('mndwi');
  var ndvi = s2.select('ndvi');
  return mndwi.gt(0).add(mndwi.gt(0.2)).multiply(3)
    .add(ndvi.gte(0.2)).add(ndvi.gte(0.4)).toByte().clip(aoi);
}

// Optical tasks are small, so they come first.
OPTICAL.forEach(function (day) {
  exportLayer(opticalClass(day), 'kosi_optical_' + day.replace(/-/g, ''), aoi, 255);
});
LABELS.forEach(function (e) {
  exportLayer(makeLabel(e[0], e[1]),
    'kosi_label_' + e[0].replace(/-/g, '') + '_orbit' + e[1], aoi, 255);
});
print('Open the Tasks tab and start the tasks, optical ones first.');
