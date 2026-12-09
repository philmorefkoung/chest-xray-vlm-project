"""Synthetic-only statistical and linkage checks for the Table 5 analysis."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import subgroup_bootstrap as analysis


def synthetic_fixture(root):
    rows = []
    for study in range(8):
        for image in range(2 if study == 0 else 1):
            rows.append(dict(dataset='mimic', split='test', patient_id=f'PATIENT_PRIVATE_{study // 2}',
                study_id=f'STUDY_PRIVATE_{study}', image_id=f'IMAGE_PRIVATE_M{study}_{image}',
                view='AP' if study < 4 else 'PA', sex='', age='',
                **{label: (study + j) % 2 for j, label in enumerate(analysis.LABELS)}))
    # Mixed projections must be excluded from both Table 5 projection strata.
    for image, view in enumerate(['AP', 'PA']):
        rows.append(dict(dataset='mimic', split='test', patient_id='PATIENT_PRIVATE_MIXED',
            study_id='STUDY_PRIVATE_MIXED', image_id=f'IMAGE_PRIVATE_MIXED_{image}', view=view,
            sex='', age='', **{label: 0 for label in analysis.LABELS}))
    for image in range(12):
        rows.append(dict(dataset='vindr', split='test', patient_id=f'PATIENT_PRIVATE_V{image}',
            study_id=f'STUDY_PRIVATE_V{image}', image_id=f'IMAGE_PRIVATE_V{image}', view='PA',
            sex=['F', 'M', 'O'][image // 4], age='040Y' if image % 4 < 2 else '070Y',
            **{label: 0 if label == 'Edema' else (image + j) % 2 for j, label in enumerate(analysis.LABELS)}))
    frame = pd.DataFrame(rows)
    manifest = root / 'PRIVATE_SOURCE_MANIFEST.csv'
    frame.to_csv(manifest, index=False)
    result_root = root / 'frozen_results'
    for method in analysis.METHODS:
        folder = result_root / ('image_models/densenet121/fraction_1' if method == 'densenet121' else 'vlm_continued')
        folder.mkdir(parents=True)
        records = []
        for dataset in ['mimic', 'vindr']:
            indices = np.flatnonzero(frame.dataset.eq(dataset).to_numpy())
            part = frame.iloc[indices]
            y = part[analysis.LABELS].to_numpy(dtype=float)
            # Ties are intentional; different model rankings produce meaningful deltas.
            logits = y * 2 - 1 + np.tile((np.arange(len(y)) % 3)[:, None], (1, 5))
            if method == 'continued_probe':
                logits = logits + np.tile((np.arange(len(y)) % 2)[:, None], (1, 5)) * .3
            filename = f'predictions_{dataset}_test.npz'
            path = folder / filename
            np.savez_compressed(path, row_index=indices, image_id=part.image_id.to_numpy(dtype=str),
                                manifest_sha256=np.asarray(analysis.sha(manifest)), logits=logits)
            records.append(dict(method='densenet121' if method == 'densenet121' else 'linear_probe_1',
                dataset=dataset, split='test', fraction=1., predictions_file=filename,
                predictions_sha256=analysis.sha(path), images=len(part),
                studies=len(part.drop_duplicates(['patient_id', 'study_id']))))
        (folder / 'results.json').write_text(json.dumps(records))
        (folder / 'completed.json').write_text(json.dumps({'complete': True}))
    return manifest, result_root


class WeightedMetricTests(unittest.TestCase):
    def test_tie_aware_metrics_match_sklearn_repeated_rows(self):
        y = np.asarray([[0, 1], [1, 0], [1, 1], [0, 0], [1, 0]], dtype=float)
        scores = np.asarray([[.2, .1], [.2, .1], [.7, .4], [.7, .6], [.9, .6]])
        weights = np.asarray([[1, 1, 1, 1, 1], [2, 0, 3, 1, 1], [0, 3, 1, 2, 0]])
        aucs, aps = analysis.weighted_metrics(y, scores, weights)
        for replica, counts in enumerate(weights):
            repeated = np.repeat(np.arange(len(y)), counts.astype(int))
            for label in range(2):
                self.assertAlmostEqual(aucs[replica, label], roc_auc_score(y[repeated, label], scores[repeated, label]), places=12)
                self.assertAlmostEqual(aps[replica, label], average_precision_score(y[repeated, label], scores[repeated, label]), places=12)

    def test_patient_cluster_draws_keep_repeated_studies_together(self):
        # Locked seed-42 draw recipe: clusters are sorted a,b,c. The first four
        # cluster count vectors are (1,1,1), (0,2,1), (2,0,1), (1,1,1).
        weights, clusters = analysis.cluster_bootstrap_weights(['a', 'a', 'b', 'c'], bootstrap=4, seed=42)
        self.assertEqual(clusters, 3)
        np.testing.assert_array_equal(weights, [[1, 1, 1, 1], [0, 0, 2, 1], [2, 2, 0, 1], [1, 1, 1, 1]])
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        # Three patients are sampled; image/study totals may vary with cluster size.
        self.assertGreater(len(np.unique(weights.sum(axis=1))), 1)

    def test_undefined_label_keeps_strict_macro_undefined(self):
        y = np.array([[0, 0], [1, 0], [0, 0], [1, 0]], dtype=float)
        scores = np.array([[0., 3.], [1., 2.], [0., 1.], [1., 0.]])
        aucs, aps = analysis.weighted_metrics(y, scores, np.ones((3, 4)))
        self.assertTrue(np.all(aucs[:, 0] == 1))
        self.assertTrue(np.isnan(aucs.mean(axis=1)).all())
        self.assertTrue(np.isnan(aps.mean(axis=1)).all())
        self.assertEqual(analysis.interval(aucs.mean(axis=1)),
                         {'low': None, 'high': None, 'valid_replicates': 0, 'invalid_replicates': 3})
        self.assertIsNone(analysis.sane({'macro': float(aucs.mean())})['macro'])


class FrozenLinkageTests(unittest.TestCase):
    def test_synthetic_end_to_end_has_14_aggregate_rows_and_no_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, results = synthetic_fixture(root)
            with redirect_stdout(io.StringIO()):
                payload = analysis.analyze(manifest, results, bootstrap=12, seed=42)
            self.assertEqual(len(payload['rows']), 14)
            self.assertEqual(len(payload['paired_model_deltas']), 14)
            self.assertEqual(payload['independent_sklearn_assertions'], 1320)
            self.assertEqual([row['subgroup'] for row in payload['rows'][::2]],
                             ['view=AP', 'view=PA', 'sex=F', 'sex=M', 'sex=O', 'age<60', 'age>=60'])
            ap = payload['rows'][0]
            self.assertEqual((ap['studies_or_images'], ap['source_images'], ap['bootstrap_clusters']), (4, 5, 2))
            self.assertEqual(payload['rows'][4]['label_set'], ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Pleural Effusion'])
            output = root / 'aggregate'
            analysis.write_outputs(payload, output)
            csv = pd.read_csv(output / 'subgroup_ci.csv')
            self.assertEqual(len(csv), 14)
            self.assertIn('macro_auroc_valid_replicates', csv)
            self.assertIn('macro_auroc_invalid_replicates', csv)
            exported = (output / 'subgroup_ci.json').read_text() + (output / 'subgroup_ci.csv').read_text()
            self.assertNotIn('PRIVATE', exported)
            self.assertNotIn(str(root), exported)
            with redirect_stdout(io.StringIO()):
                repeated = analysis.analyze(manifest, results, bootstrap=12, seed=42)
            self.assertEqual(payload['rows'], repeated['rows'])
            self.assertEqual(payload['paired_model_deltas'], repeated['paired_model_deltas'])

    def test_corrupt_or_misaligned_prediction_cannot_be_analyzed(self):
        for defect, message in [('hash', 'SHA256 mismatch'), ('index', 'row_index mismatch'),
                                ('float_index', 'row_index mismatch'), ('identity', 'image_id mismatch'),
                                ('manifest', 'manifest SHA256 mismatch')]:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                manifest, results = synthetic_fixture(Path(directory))
                folder = results / 'image_models/densenet121/fraction_1'
                prediction = folder / 'predictions_mimic_test.npz'
                if defect == 'hash':
                    prediction.write_bytes(prediction.read_bytes() + b'corruption')
                else:
                    with np.load(prediction, allow_pickle=False) as data:
                        arrays = {name: data[name].copy() for name in data.files}
                    if defect == 'index':
                        arrays['row_index'] = arrays['row_index'][::-1]
                    elif defect == 'float_index':
                        arrays['row_index'] = arrays['row_index'].astype(float) + .1
                    elif defect == 'identity':
                        arrays['image_id'][0] = 'WRONG_IMAGE'
                    elif defect == 'manifest':
                        arrays['manifest_sha256'] = np.asarray('0' * 64)
                    np.savez_compressed(prediction, **arrays)
                    records = analysis.read(folder / 'results.json')
                    records[0]['predictions_sha256'] = analysis.sha(prediction)
                    (folder / 'results.json').write_text(json.dumps(records))
                frame = analysis.load_manifest(manifest)
                with self.assertRaisesRegex(ValueError, message):
                    analysis.load_prediction_panel(frame, results, 'densenet121', 'mimic')

    def test_missing_inputs_are_actionable_and_create_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, 'Supply the matching manifest'):
                analysis.analyze(root / 'missing.csv', root / 'missing_results')
            manifest, results = synthetic_fixture(root)
            prediction = results / 'vlm_continued/predictions_vindr_test.npz'
            prediction.unlink()
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(FileNotFoundError, 'saved prediction NPZ'):
                analysis.analyze(manifest, results, bootstrap=2)
            self.assertFalse((root / 'subgroup_ci.json').exists())


if __name__ == '__main__':
    unittest.main()
