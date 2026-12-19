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
