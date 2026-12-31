/*
  STEP 4: 11 export tasks.
    optical_YYYYMMDD  (7) : how wet and how green each clear pixel looked to
                            Sentinel-2 within 3 days of each radar image.
                            Used to separate open water from wet green crops.
    elevation_dm, hand_dm, upstream_area, landcover_2021 (4) :
                            the fixed map layers for the flood models.

  WHERE TO RUN: https://code.earthengine.google.com  (new script, paste, Run,
  then start all 11 tasks in the Tasks tab)
*/

var EVENTS = ['2017-08-25', '2020-07-16', '2020-09-26', '2021-08-28',
  '2022-10-10', '2024-07-19', '2024-09-29'];
var MAX_DAYS_APART = 3;
var CLEAR_SCORE = 0.6;
var FOLDER = 'ghaghara_rapti';

// ---------------- STUDY AREA (same as before) ----------------
var towns = ee.Geometry.MultiPoint([
  [83.3732, 26.7606], [83.5670, 27.1466], [83.0900, 27.2800]
]);
var districts = ee.FeatureCollection('FAO/GAUL/2015/level2').filterBounds(towns);
var aoi = districts.geometry();
var wider = aoi.buffer(5000, 100).bounds(100);   // margin for river distance

function exportLayer(image, name, region, noData) {
  Export.image.toDrive({
    image: image.unmask(noData, false),
    description: name,
    folder: FOLDER,
    region: region,
    scale: 30,
    crs: 'EPSG:32644',
    maxPixels: 1e10,
    formatOptions: {noData: noData}
  });
}

// ---------------- OPTICAL CLASSES ----------------
// Code = 3 x wetness + greenness, so 0 to 8; 255 = cloud or no image.
//   wetness   (MNDWI): 0 = up to 0,    1 = 0 to 0.2,    2 = above 0.2
//   greenness (NDVI) : 0 = below 0.2,  1 = 0.2 to 0.4,  2 = 0.4 or more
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
  var wetness = mndwi.gt(0).add(mndwi.gt(0.2));
  var greenness = ndvi.gte(0.2).add(ndvi.gte(0.4));
  return wetness.multiply(3).add(greenness).toByte().clip(aoi);
}

EVENTS.forEach(function (day) {
  exportLayer(opticalClass(day), 'optical_' + day.replace(/-/g, ''), aoi, 255);
});

// ---------------- FIXED MAP LAYERS ----------------
var elevation = ee.ImageCollection('COPERNICUS/DEM/GLO30')
  .filterBounds(wider).select('DEM')
  .map(function (im) { return im.resample('bilinear'); })
  .mosaic();
exportLayer(elevation.multiply(10).round().toInt16(),
  'elevation_dm', wider, -32768);                 // tenths of a metre

var merit = ee.Image('MERIT/Hydro/v1_0_1');
exportLayer(merit.select('hnd').multiply(10).round().toInt16(),
  'hand_dm', wider, -32768);                      // tenths of a metre
exportLayer(merit.select('upa').toFloat(),
  'upstream_area', wider, -9999);                 // square kilometres

var landcover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
exportLayer(landcover.toByte(), 'landcover_2021', wider, 0);

Map.centerObject(districts, 9);
Map.addLayer(landcover.clip(aoi), {}, 'Land cover 2021');
print('Ready. Start all 11 tasks in the Tasks tab.');
