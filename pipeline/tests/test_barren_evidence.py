import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "02_labels"))

from build_labels import load_documented_barren_holes


class BarrenEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.dh = gpd.GeoDataFrame(
            [{
                "objectid": 123,
                "rept_no": "REPORT-1",
                "label": "DH-1",
                "length_m": 300.0,
                "geometry": Point(0.0, 0.0),
            }],
            crs="EPSG:2953",
        )

    def test_empty_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "barren.csv"
            manifest.write_text(
                "geonb_objectid,assessment_report_no,collar_evidence,depth_m,"
                "geology,assay_evidence,barren_conclusion,source_document\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "No documented barren drill holes"):
                load_documented_barren_holes(self.dh, manifest)

    def test_incomplete_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "barren.csv"
            pd.DataFrame([{
                "geonb_objectid": 123,
                "assessment_report_no": "REPORT-1",
                "collar_evidence": "Table 2",
                "depth_m": 300.0,
                "geology": "Logging complete",
                "assay_evidence": "",
                "barren_conclusion": "No VMS mineralization",
                "source_document": "REPORT-1.pdf",
            }]).to_csv(manifest, index=False)

            with self.assertRaisesRegex(ValueError, "No evidence-manifest rows"):
                load_documented_barren_holes(self.dh, manifest)

    def test_complete_row_is_retained(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "barren.csv"
            pd.DataFrame([{
                "geonb_objectid": 123,
                "assessment_report_no": "REPORT-1",
                "collar_evidence": "Table 2",
                "depth_m": 300.0,
                "geology": "Complete lithology and sulfide log",
                "assay_evidence": "Relevant intervals assayed with QA/QC",
                "barren_conclusion": "No VMS-style economic mineralization",
                "source_document": "REPORT-1.pdf",
            }]).to_csv(manifest, index=False)

            result = load_documented_barren_holes(self.dh, manifest)

            self.assertEqual(len(result), 1)
            self.assertEqual(int(result.iloc[0]["geonb_objectid"]), 123)
            self.assertEqual(result.iloc[0]["assessment_report_no"], "REPORT-1")


if __name__ == "__main__":
    unittest.main()
