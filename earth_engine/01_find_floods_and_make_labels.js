/*
  STEP 1 of the new paper: find flood dates and make flood / dry labels.
  Needs nothing from the earlier papers. All data are free.

  WHERE TO RUN: https://code.earthengine.google.com  (paste, press Run)

  FIRST RUN  (MODE = 'scan')
    Creates one export task per year. Open the Tasks tab and start each one.
    Each CSV lists every radar overpass, the area it saw, and the % flooded.
    The dates with the highest flooded_pct are your candidate flood events.

  SECOND RUN (MODE = 'label')
    Put one chosen day and orbit from the CSV below, then press Run.
    Shows the map and exports a label raster:
      1 = seen flooded, 0 = seen dry, 2 = uncertain (never train on this).

  The thresholds are STARTING VALUES. Check them against cloud-free optical
  images before you use any label, and report that check in the paper.
*/

// ---------------- SETTINGS ----------------
var MODE = 'scan';                 // 'scan' first, then 'label'
var YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];
var EVENT_DAY = 'YYYY-MM-DD';      // label mode: copy from the scan CSV
var EVENT_ORBIT = 0;               // label mode: copy from the scan CSV

var FLOOD_VV_MAX = -15;            // dB: flooded pixels are darker than this
var FLOOD_DROP_MAX = -3;           // dB: and darker than the dry season by 3+
var DRY_DROP_MIN = -1.5;           // dB: dry pixels changed less than this
var MAX_HAND = 20;                 // m above nearest drainage
var FOLDER = 'ghaghara_rapti';     // Google Drive folder

// ---------------- STUDY AREA ----------------
// Districts are picked by a point inside each one, so spelling cannot fail.
var towns = ee.Geometry.MultiPoint([
  [83.3732, 26.7606],              // Gorakhpur
  [83.5670, 27.1466],              // Maharajganj
  [83.0900, 27.2800]               // Naugarh, Siddharthnagar
]);
var districts = ee.FeatureCollection('FAO/GAUL/2015/level2').filterBounds(towns);
var aoi = districts.geometry();
print('CHECK: must be your three districts', districts.aggregate_array('ADM2_NAME'));
print('CHECK: area in km2 (earlier papers used 9302)', aoi.area(100).divide(1e6));
Map.centerObject(districts, 9);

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

// Dry-season reference: March to May, all years, matched by orbit.
var dryAll = s1.filterDate('2017-01-01', '2026-01-01')
  .filter(ee.Filter.calendarRange(3, 5, 'month'));
var orbitsWithReference = dryAll.aggregate_array('orbit').distinct();

// Land that must not become a flood label.
var permanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('seasonality').unmask(0).gte(10);
var lowLand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').lte(MAX_HAND);
var usable = permanentWater.not().and(lowLand);

// One label image for one overpass.
function makeLabel(day, orbit) {
  var wet = s1.filter(ee.Filter.eq('day', day))
    .filter(ee.Filter.eq('orbit', orbit)).mosaic();
  var dry = dryAll.filter(ee.Filter.eq('orbit', orbit)).median();
  var wetSmooth = wet.focalMedian(30, 'circle', 'meters');
  var drySmooth = dry.focalMedian(30, 'circle', 'meters');
  var drop = wetSmooth.subtract(drySmooth);

  var flooded = wetSmooth.lt(FLOOD_VV_MAX).and(drop.lt(FLOOD_DROP_MAX));
  var seenDry = drop.gt(DRY_DROP_MIN).and(wetSmooth.gte(FLOOD_VV_MAX));
  return ee.Image(2)
    .where(seenDry, 0)
    .where(flooded, 1)
    .updateMask(drop.mask())
    .updateMask(usable)
    .rename('label')
    .toByte()
    .clip(aoi);
}

// ---------------- MODE 1: SCAN ----------------
function scanYear(year) {
  var overpasses = s1
    .filterDate(year + '-06-15', year + '-10-16')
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
        reducer: ee.Reducer.sum(),
        geometry: aoi,
        scale: 100,
        maxPixels: 1e10,
        tileScale: 4
      });
    var flooded = ee.Number(ee.List([sums.get('flooded'), 0])
      .reduce(ee.Reducer.firstNonNull()));
    var seen = ee.Number(ee.List([sums.get('seen'), 0])
      .reduce(ee.Reducer.firstNonNull()));
    return ee.Feature(null, {
      day: day,
      orbit: orbit,
      seen_km2: seen,
      flooded_km2: flooded,
      flooded_pct: flooded.divide(seen.max(1)).multiply(100)
    });
  }));

  Export.table.toDrive({
    collection: table,
    description: 'flood_scan_' + year,
    folder: FOLDER,
    fileFormat: 'CSV',
    selectors: ['day', 'orbit', 'seen_km2', 'flooded_km2', 'flooded_pct']
  });
}

// ---------------- MODE 2: LABEL ----------------
function showAndExportLabel() {
  var label = makeLabel(EVENT_DAY, EVENT_ORBIT);
  var radar = s1.filter(ee.Filter.eq('day', EVENT_DAY))
    .filter(ee.Filter.eq('orbit', EVENT_ORBIT)).mosaic().clip(aoi);
  Map.addLayer(radar, {min: -22, max: -5}, 'Radar VV on ' + EVENT_DAY);
  Map.addLayer(label, {min: 0, max: 2, palette: ['d9c89e', '1f5fbf', '9a9a9a']},
    'Label: tan dry, blue flooded, grey uncertain');
  Export.image.toDrive({
    image: label.unmask(255, false),      // 255 = no data
    description: 'label_' + EVENT_DAY.replace(/-/g, '') + '_orbit' + EVENT_ORBIT,
    folder: FOLDER,
    region: aoi,
    scale: 30,
    crs: 'EPSG:32644',             // UTM zone 44N
    maxPixels: 1e10,
    formatOptions: {noData: 255}
  });
}

if (MODE === 'scan') {
  YEARS.forEach(scanYear);
  print('Now open the Tasks tab and start the flood_scan tasks.');
} else if (EVENT_DAY === 'YYYY-MM-DD') {
  print('Set EVENT_DAY and EVENT_ORBIT from the scan CSV first.');
} else {
  showAndExportLabel();
  print('Check the map, then start the label task in the Tasks tab.');
}
