# ReAnalysis-VMS-Deposit
Yes—if “Bathurst Mining Camp” is the intended study domain, the master boundary should preferably come from an authoritative BMC/study-area polygon, not from the current arbitrary intersection of sensor footprints.

I would separate these concepts:

- **Study/master boundary:** Bathurst Mining Camp polygon or project-defined camp boundary.
- **Evidence availability:** per-raster footprints and nodata/zero-padded masks.
- **Model/mapping domain:** study boundary, with or without a sensor-coverage mask, depending on the scientific rule.
- **Output grid:** a 100 m grid snapped/aligned to the study boundary.

Using the sensor intersection as the master boundary can unnecessarily exclude parts of the camp or incorrectly redefine the study area. Conversely, using the processed geochemistry extent would probably be much broader than the camp and introduce non-study areas.

The appropriate workflow is:

1. Use the authoritative BMC/study-area polygon to define the grid extent.
2. Snap its bounds to a 100 m grid origin and resample/clip all rasters to that grid.
3. Preserve nodata and sensor coverage; do not silently treat missing rasters or padded borders as valid zero evidence.
4. Apply a separate footprint/coverage mask if a restricted mapping domain is desired.

The `studyArea` shapefile was deleted in the earlier cleanup, and no retained BMC boundary polygon is present. Please restore/provide the project’s authoritative camp boundary (for example `studyArea.shp`/`studyArea.gpkg`) or give a reference boundary/coordinates. After it is available, I should replace the alignment script’s hard-coded intersection bounds with that boundary, rather than proceeding with the current common-footprint assumption.

# Bathurst Camp VMS Study

## Methodology

### Study-boundary development

Two spatial boundaries were developed for this study:

1. an irregular boundary representing the spatial extent with at least 80% valid
   evidence coverage; and
2. a rectangular bounding box representing the outer, project-scale study
   boundary.

The two boundaries serve different purposes and should not be used interchangeably.
The irregular boundary is a derived data-coverage mask. The rectangular bounding box
is the preferred outer study boundary for clipping datasets, producing regional
maps and maintaining a consistent project extent.

### Source data and common raster grid

The boundary analysis used the 36 aligned evidence rasters in
`data/processed/aligned_100m/`: 25 till-geochemistry/PCA/factor-analysis rasters
and 11 geophysical rasters. The rasters are aligned to EPSG:2953 on the project
100 m grid. The aligned grid has a nominal extent of approximately
2482075--2562375 m Easting and 7563912.5--7627912.5 m Northing.

Validity was evaluated separately for each raster and pixel:

- geochemistry rasters were treated as valid wherever the raster value was not
  nodata, including legitimate zero values;
- gravity, magnetic and radiometric rasters were treated as invalid if the value
  was nodata or zero-padding; and
- non-finite values were treated as invalid.

The distinction is necessary because zero can be a meaningful geochemical
value but is used as padding or invalid background in some geophysical rasters.
Nodata and padding rules should be revisited if source rasters are changed or
reprocessed.

### Irregular 80% coverage boundary

For every 100 m pixel, the number of valid aligned rasters was calculated.
A pixel was retained in the primary coverage mask when at least 80% of the 36
rasters were valid:

\[
\lceil 36 \times 0.80 \rceil = \lceil 28.8 \rceil = 29
\]

Thus, a pixel entered the 80% mask when at least 29 of 36 rasters were valid.
This threshold does not imply that the same 29 rasters are valid at every pixel;
the set of valid rasters can differ spatially.

The resulting mask contains 389,333 pixels, equivalent to approximately
3,893.33 km². Polygonizing the mask produced
`bathurst_all_data_80pct_irregular_boundary.gpkg`. It is intentionally irregular
because it follows the raster-derived coverage footprint.

The 80% mask retains all 45 catalogue deposits in the current positive-label
dataset. For comparison, the strict complete-case mask, requiring all 36 rasters
to be valid, contains about 2,768 km² and retains 43 of the 45 deposits;
Pabineau and Chester are outside that strict mask. The strict mask is therefore
retained as a sensitivity/completeness view rather than as the primary study
boundary.

### Rectangular outer study boundary

The irregular coverage polygon was also summarized by its coordinate envelope.
The rectangular boundary has bounds:

- west/easting minimum: 2483775.0 m
- east/easting maximum: 2562375.0 m
- south/northing minimum: 7563912.5 m
- north/northing maximum: 7627912.5 m

The resulting EPSG:2953 rectangle is 78,600 m by 64,000 m and has an area of
approximately 5,030.4 km². It is stored as
`bathurst_all_data_80pct_bounding_box.gpkg`.

The rectangle was selected as the preferred **outer project/study boundary**
because it is easier to communicate, distribute and use consistently across
geophysics, geochemistry, geology, occurrence, drill-hole and future datasets.
It avoids presenting a survey-coverage edge as though it were a geological or
administrative camp boundary.

### Intended use of the two boundaries

The boundaries are intended to be used at different stages:

- the rectangular GPKG should be used as the outer camp-scale study extent;
- the irregular 80% polygon or corresponding 100 m mask should be used to
  identify the area having sufficient evidence coverage;
- detailed 100 m results may be shown or modeled within the coverage mask,
  while lower-coverage or uncovered parts of the rectangle are explicitly
  masked or labelled;
- all results should report which boundary was used and whether targets were
  inside the coverage mask.

Using the bounding box alone as a hard prediction boundary could imply that
all pixels have comparable evidence: approximately 1,137 km² of the rectangle
is outside the irregular 80% mask (based on the areas stated above). For that
reason, the rectangle should be treated as an outer study extent and the coverage
mask as the primary evidence-supported modeling domain unless and until a
geologically or administratively defined boundary is adopted.

### Quality control and limitations

- Boundary results depend on source-raster nodata, zero-padding and reprocessing
  choices.
- Coverage counts are not a substitute for data quality or geological
  representativeness.
- The 80% threshold is a practical, reproducible coverage rule rather than a
  statistically determined optimum.
- The rectangular boundary is a coordinate envelope of the irregular coverage
  boundary, not a geological Bathurst Camp polygon.
- If a formal or geological camp boundary becomes available, it should be
  evaluated separately and may replace or supplement the rectangular envelope.
- For spatial modeling, a coverage count or sensor-coverage raster should accompany
  outputs, and deposits or targets outside the mask should be identified rather
  than silently omitted.