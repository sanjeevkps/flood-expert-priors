/*
  SECOND BASIN: Kosi plain, north Bihar
  Districts: Darbhanga, Supaul, Saharsa, Madhepura, Khagaria

  WHERE TO RUN: https://code.earthengine.google.com  (new script, paste, Run)

  FIRST RUN  (MODE = 'start')
    Check the district names and area in the Console, then start the tasks:
      5 map layers  : kosi_district_mask, kosi_elevation_dm, kosi_hand_dm,
                      kosi_upstream_area, kosi_landcover_2021
      9 flood scans : kosi_scan_2017 ... kosi_scan_2025
    Files go to the Google Drive folder "kosi".

  SECOND RUN (MODE = 'events')
    Only after the scan files have been checked and EVENTS has been filled in.
    Exports one flood label and one optical layer per event.

  The flood thresholds are the SAME as for the first basin. Do not change them:
  the second basin is a fair test only if the rules were fixed beforehand.
*/

// ---------------- SETTINGS ----------------
var MODE = 'events';               // 'start' is finished; now 'events'
var EVENTS = [
  // Chosen by the rule fixed before the scan was seen
  ['2017-08-20', 85],
  ['2019-10-03', 85],
  ['2020-08-07', 121],
  ['2021-08-23', 85],
  ['2024-08-10', 121]
];
var YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];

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

// ---------------- MODE 1: MAP LAYERS AND SCAN ----------------
function exportMapLayers() {
  Export.image.toDrive({
    image: ee.Image(1).clip(aoi).unmask(0, false).toByte(),
    description: 'kosi_district_mask',
    folder: FOLDER, region: aoi, scale: 30, crs: CRS, maxPixels: 1e10
  });
  var elevation = ee.ImageCollection('COPERNICUS/DEM/GLO30')
    .filterBounds(wider).select('DEM')
    .map(function (im) { return im.resample('bilinear'); })
    .mosaic();
  exportLayer(elevation.multiply(10).round().toInt16(), 'kosi_elevation_dm', wider, -32768);
  var merit = ee.Image('MERIT/Hydro/v1_0_1');
  exportLayer(merit.select('hnd').multiply(10).round().toInt16(), 'kosi_hand_dm', wider, -32768);
  exportLayer(merit.select('upa').toFloat(), 'kosi_upstream_area', wider, -9999);
  var landcover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
  exportLayer(landcover.toByte(), 'kosi_landcover_2021', wider, 0);
}

function scanYear(year) {
  var overpasses = s1
    // Events count from 1 August. 27 July is needed for the five-day check.
    .filterDate(year + '-07-27', year + '-10-16')
    .filter(ee.Filter.inList('orbit', orbitsWithReference))
    .distinct(['day', 'orbit']);
  var table = ee.FeatureCollection(overpasses.map(function (im) {
    var day = im.getString('day');
    var orbit = im.getNumber('orbit');
    var label = makeLabel(day, orbit);
    var km2 = ee.Image.pixelArea().divide(1e6);
    var sums = km2.updateMask(label.eq(1)).rename('flooded')
      .addBands(km2.updateMask(label.gte(0)).rename('seen'))
      .reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 100,
        maxPixels: 1e10, tileScale: 4
      });
    var flooded = ee.Number(ee.List([sums.get('flooded'), 0])
      .reduce(ee.Reducer.firstNonNull()));
    var seen = ee.Number(ee.List([sums.get('seen'), 0])
      .reduce(ee.Reducer.firstNonNull()));
    return ee.Feature(null, {
      day: day, orbit: orbit, seen_km2: seen, flooded_km2: flooded,
      flooded_pct: flooded.divide(seen.max(1)).multiply(100)
    });
  }));
  Export.table.toDrive({
    collection: table,
    description: 'kosi_scan_' + year,
    folder: FOLDER,
    fileFormat: 'CSV',
    selectors: ['day', 'orbit', 'seen_km2', 'flooded_km2', 'flooded_pct']
  });
}

// ---------------- MODE 2: LABELS AND OPTICAL LAYERS ----------------
// Optical code = 3 x wetness + greenness, 0 to 8; 255 = cloud or no image.
var clearScore = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function opticalClass(day) {
  var centre = ee.Date(day);
  var s2 = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(centre.advance(-MAX_DAYS_APART, 'day'),
      centre.advance(MAX_DAYS_APART + 1, 'day'))
    .linkCollection(clearScore, ['cs_cdf'])
    .map(function (im) {
      return im.normalizedDifference(['B3', 'B11']).rename('mndwi')
        .addBands(im.normalizedDifference(['B8', 'B4']).rename('ndvi'))
        .updateMask(im.select('cs_cdf').gte(CLEAR_SCORE));
    }).median();
  var mndwi = s2.select('mndwi');
  var ndvi = s2.select('ndvi');
  return mndwi.gt(0).add(mndwi.gt(0.2)).multiply(3)
    .add(ndvi.gte(0.2)).add(ndvi.gte(0.4)).toByte().clip(aoi);
}

function exportEvents() {
  EVENTS.forEach(function (e) {
    var name = e[0].replace(/-/g, '');
    exportLayer(makeLabel(e[0], e[1]), 'kosi_label_' + name + '_orbit' + e[1], aoi, 255);
    exportLayer(opticalClass(e[0]), 'kosi_optical_' + name, aoi, 255);
  });
}

if (MODE === 'start') {
  exportMapLayers();
  YEARS.forEach(scanYear);
  print('If both checks are right, open Tasks. Start kosi_scan_2017 first.');
} else if (EVENTS.length === 0) {
  print('EVENTS is empty. Send the scan files first to get the event list.');
} else {
  exportEvents();
  print('Open the Tasks tab and start all kosi_label and kosi_optical tasks.');
}
