/*
  STEP 2: export label rasters for the candidate flood events found in step 1,
  and show one event beside an optical image so you can check it by eye.

  WHERE TO RUN: https://code.earthengine.google.com  (new script, paste, Run)

  FIRST: set CHECK_EVENT (0 to 8) and look at the map layers. No tasks needed.
  THEN:  open the Tasks tab and start the tasks one at a time.

  Label values: 1 = seen flooded, 0 = seen dry, 2 = uncertain, 255 = no data.
  'july_recurrence' = in how many of the 9 years a pixel was labelled flooded at
  least once in July. High values can mean rice fields OR land that truly floods
  often, so it is a warning layer, not a mask.
*/

// ---------------- SETTINGS ----------------
var CHECK_EVENT = 0;               // which event to show on the map (0 to 8)
var EVENTS = [                     // all on track 158, which sees all 3 districts
  '2017-08-25',                    // 0
  '2019-07-10',                    // 1
  '2020-07-16',                    // 2
  '2020-09-26',                    // 3
  '2021-08-28',                    // 4
  '2022-10-10',                    // 5
  '2024-07-07',                    // 6  largest, but may include wet rice fields
  '2024-07-19',                    // 7  same flood, later date, for comparison
  '2024-09-29'                     // 8
];
var ORBIT = 158;
var YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];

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

function exportByte(image, name) {
  Export.image.toDrive({
    image: image.clip(aoi).unmask(255, false).toByte(),   // false = also outside the districts
    description: name,
    folder: FOLDER,
    region: aoi,
    scale: 30,
    crs: 'EPSG:32644',
    maxPixels: 1e10,
    formatOptions: {noData: 255}
  });
}

// ---------------- EXPORT TASKS ----------------
EVENTS.forEach(function (day) {
  exportByte(makeLabel(day), 'label_' + day.replace(/-/g, '') + '_orbit' + ORBIT);
});

var julyByYear = ee.ImageCollection(YEARS.map(function (year) {
  var days = s1.filterDate(year + '-07-01', year + '-08-01').distinct('day');
  return ee.ImageCollection(days.map(function (im) {
    return makeLabel(im.getString('day')).eq(1).toByte();
  })).max();
}));
exportByte(julyByYear.sum(), 'july_recurrence_orbit' + ORBIT);

// ---------------- VISUAL CHECK ----------------
var day = EVENTS[CHECK_EVENT];
var centre = ee.Date(day);
var optical = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
  .filterBounds(aoi)
  .filterDate(centre.advance(-5, 'day'), centre.advance(6, 'day'))
  .sort('CLOUDY_PIXEL_PERCENTAGE', false);   // clearest image drawn on top

print('Event shown', day);
print('Sentinel-2 images within 5 days', optical.size());
print('Their cloud %', optical.aggregate_array('CLOUDY_PIXEL_PERCENTAGE'));

Map.centerObject(districts, 9);
Map.addLayer(optical.mosaic().clip(aoi),
  {bands: ['B11', 'B8', 'B4'], min: 0, max: 4000},
  'Optical: water dark blue or black, crops green, cloud pale');
Map.addLayer(drySmooth.clip(aoi), {min: -22, max: -5}, 'Radar, dry season', false);
Map.addLayer(radarOn(day).clip(aoi), {min: -22, max: -5}, 'Radar, ' + day, false);
Map.addLayer(makeLabel(day).clip(aoi),
  {min: 0, max: 2, palette: ['d9c89e', '1f5fbf', '9a9a9a']},
  'Label: tan dry, blue flooded, grey uncertain');
