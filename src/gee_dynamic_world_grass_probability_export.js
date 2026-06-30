// Dynamic World annual grass probability export for Northwest China grassland study.
//
// Run in the Google Earth Engine Code Editor after importing `studyArea`.
// `studyArea` should be the exact project study-area polygon, not a coarse bbox.
// Output is intended as a validation/sensitivity layer for MCD12Q1, not as the
// historical 2001-2024 baseline mask.

var startYear = 2016;
var endYear = 2024;
var growingSeasonStart = 4;
var growingSeasonEnd = 10;
var targetCrs = 'EPSG:6933';
var targetScale = 1000;

var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1');

function annualGrass(year) {
  year = ee.Number(year);
  var start = ee.Date.fromYMD(year, growingSeasonStart, 1);
  var end = ee.Date.fromYMD(year, growingSeasonEnd, 31);
  var annual = dw
    .filterBounds(studyArea)
    .filterDate(start, end)
    .select(['grass', 'label'])
    .median();

  var grassProb = annual.select('grass').rename('dw_grass_probability');
  var confidentGrass = grassProb.gte(0.5).rename('dw_grass_ge_0p5');
  var lenientGrass = grassProb.gte(0.3).rename('dw_grass_ge_0p3');
  var strictGrass = grassProb.gte(0.7).rename('dw_grass_ge_0p7');

  return grassProb
    .addBands([lenientGrass, confidentGrass, strictGrass])
    .set('year', year)
    .set('system:index', year.format());
}

var years = ee.List.sequence(startYear, endYear);
var annualCollection = ee.ImageCollection(years.map(annualGrass));

years.evaluate(function(yearList) {
  yearList.forEach(function(year) {
    var image = annualCollection
      .filter(ee.Filter.eq('year', year))
      .first()
      .clip(studyArea);

    Export.image.toDrive({
      image: image,
      description: 'nw_dynamic_world_grass_probability_' + year,
      folder: 'nw_grassland_dynamic_world',
      fileNamePrefix: 'nw_dynamic_world_grass_probability_' + year,
      region: studyArea,
      crs: targetCrs,
      scale: targetScale,
      maxPixels: 1e13,
      fileFormat: 'GeoTIFF'
    });
  });
});
