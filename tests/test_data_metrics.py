"""Focused correctness checks for label alignment, leakage and undefined metrics."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_data import LABELS, canonical_chexpert_path, harmonize_labels, make_mimic, load_rgb, read_vindr_demographics
from vlm_metrics import aggregate_study_logits, bootstrap_metrics, multilabel_metrics, age_in_years


class DataMetricsTests(unittest.TestCase):
    def test_named_labels_and_explicit_uncertainty(self):
        table = pd.DataFrame({"Edema": [1, -1], "Pleural Effusion": [0, np.nan],
                              "Consolidation": [0, 1], "Atelectasis": [-1, 1],
                              "Cardiomegaly": [np.nan, 0]})
        y, counts = harmonize_labels(table)
        np.testing.assert_array_equal(y.iloc[0], [0, 0, 0, 1, 0])
        self.assertEqual(counts["Atelectasis"]["uncertain_to_zero"], 1)
        with self.assertRaises(ValueError):
            harmonize_labels(table.drop(columns="Edema"))

    def test_missing_images_and_missing_label_rows_are_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "files").mkdir()
            for name in ["train_image", "val_image", "unlabeled", "lateral"]:
                (root / "files" / (name + ".jpg")).touch()
            entries = [("train_image", "1", "11", "train", "AP"),
                       ("val_image", "2", "22", "validate", "PA"),
                       ("missing_image", "3", "33", "test", "AP"),
                       ("unlabeled", "4", "44", "train", "AP"),
                       ("lateral", "5", "55", "train", "LATERAL")]
            frame = pd.DataFrame(entries, columns=["dicom_id", "subject_id", "study_id", "split", "ViewPosition"])
            frame.drop(columns="ViewPosition").to_csv(root / "mimic-cxr-2.0.0-split.csv.gz", index=False)
            frame.drop(columns="split").to_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz", index=False)
            labels = frame.loc[frame.study_id.ne("44"), ["subject_id", "study_id"]].copy()
            for name in reversed(LABELS):
                labels[name] = 1 if name == "Edema" else 0
            labels.to_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz", index=False)
            actual, audit = make_mimic(root)
            self.assertEqual(set(actual.image_id), {"train_image", "val_image"})
            self.assertEqual(set(actual.split), {"train", "validate"})
            self.assertEqual(int(actual.Edema.sum()), 2)
            self.assertEqual(audit["official_eligible_frontal"]["images"], 3)
            self.assertEqual(audit["frontal_images_with_entire_label_row_missing_excluded"], 1)

    def test_chexpert_normalization(self):
        paths = pd.Series(["CheXpert-v1.0/test/patient1/study2", "CheXpert\\test\\patient1\\study2"])
        self.assertEqual(canonical_chexpert_path(paths).tolist(), ["test/patient1/study2"] * 2)

    def test_strict_macro_is_undefined_for_absent_disease(self):
        y = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 0, 1]])
        result = multilabel_metrics(y, y.astype(float))
        self.assertIsNone(result["macro_auroc"])
        self.assertIsNone(result["macro_average_precision"])
        self.assertEqual(result["auroc_defined_labels"], 4)
        self.assertEqual(result["per_label"]["Atelectasis"]["auroc"], 1.)

    def test_study_aggregation_keeps_labels_aligned(self):
        frame = pd.DataFrame({"dataset": ["test"] * 3, "patient_id": ["b", "a", "b"],
                              "study_id": ["b1", "a1", "b1"], "view": ["AP", "PA", "PA"]})
        for label in LABELS:
            frame[label] = [1, 0, 1]
        logits = np.repeat(np.array([[2.], [-1.], [4.]]), 5, axis=1)
        metadata, aggregated = aggregate_study_logits(frame, logits)
        self.assertEqual(metadata.study_id.tolist(), ["b1", "a1"])
        self.assertEqual(metadata.view.tolist(), ["mixed", "PA"])
        np.testing.assert_array_equal(aggregated[:, 0], [3., -1.])
        frame.loc[2, "Edema"] = 0
        with self.assertRaises(ValueError):
            aggregate_study_logits(frame, logits)

    def test_patient_bootstrap_reproducible(self):
        y = np.repeat(np.array([[0], [0], [1], [1]]), 5, axis=1)
        score = y * 2. - 1.
        result = bootstrap_metrics(y, score, ["negative", "negative", "positive", "positive"], n_bootstrap=30, seed=10)
        again = bootstrap_metrics(y, score, ["negative", "negative", "positive", "positive"], n_bootstrap=30, seed=10)
        self.assertEqual(result, again)
        self.assertEqual(result["bootstrap"]["clusters"], 2)
        self.assertGreater(result["bootstrap"]["intervals"]["macro_auroc"]["invalid_replicates"], 0)

    def test_dicom_high_bit_depth_and_polarity(self):
        import pydicom
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.dicom"
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = pydicom.uid.ComputedRadiographyImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            d = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
            d.Rows, d.Columns, d.SamplesPerPixel = 2, 2, 1
            d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 12, 11, 0
            d.PhotometricInterpretation = "MONOCHROME1"
            d.PixelData = np.array([[0, 1000], [2000, 4000]], dtype="<u2").tobytes()
            d.save_as(path, enforce_file_format=True)
            rendered = np.asarray(load_rgb(path))
            self.assertEqual(rendered.shape, (2, 2, 3))
            self.assertEqual(int(rendered[0, 0, 0]), 255)
            self.assertEqual(int(rendered[1, 1, 0]), 0)
            self.assertGreater(int(rendered[0, 1, 0]), int(rendered[1, 0, 0]))

    def test_vindr_header_demographics_preserve_units_and_missingness(self):
        import pydicom
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        with tempfile.TemporaryDirectory() as temporary:
            for name, age, sex in [("years", "045Y", "F"), ("months", "006M", "M"), ("missing", None, None)]:
                path = Path(temporary) / (name + ".dicom")
                meta = FileMetaDataset()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                meta.MediaStorageSOPClassUID = pydicom.uid.ComputedRadiographyImageStorage
                meta.MediaStorageSOPInstanceUID = generate_uid()
                data = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
                if age is not None:
                    data.PatientAge = age
                if sex is not None:
                    data.PatientSex = sex
                data.PatientBirthDate = "19700101"
                data.PatientID = "synthetic-not-to-be-read"
                data.save_as(path, enforce_file_format=True)
                observed = read_vindr_demographics(path)
                self.assertEqual(observed, {"age": age, "sex": sex})
                self.assertNotIn("PatientID", observed)
                self.assertNotIn("PatientBirthDate", observed)
        ages = age_in_years(pd.DataFrame({"dataset": ["vindr"] * 4 + ["chexpert"],
                                          "age": ["045Y", "006M", None, "45", 45]}))
        self.assertEqual(ages.iloc[0], 45)
        self.assertTrue(ages.iloc[1:4].isna().all())
        self.assertEqual(ages.iloc[4], 45)


if __name__ == "__main__":
    unittest.main()
