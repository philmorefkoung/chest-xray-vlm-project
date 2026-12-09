"""Synthetic BenchMD provenance, live integration and label-equivalence checks."""
import ast
from itertools import permutations
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import benchmd_harmonization as benchmd
import vlm_data


class BenchMDProvenanceTests(unittest.TestCase):
    def test_constants_and_operations_trace_to_pinned_verbatim_source(self):
        source = ROOT / 'third_party/benchmd/upstream/chexpert.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        dictionary = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'CHEXPERT_LABELS' for target in node.targets))
        upstream_labels = ast.literal_eval(dictionary)  # Literal data only; never executes upstream code.
        upstream_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'CheXpert')
        assignment = next(node.value for node in upstream_class.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'CHEXPERT_LABELS_IDX' for target in node.targets))
        names = [ast.literal_eval(node.slice) for node in assignment.args[0].elts]
        upstream_indices = [upstream_labels[name] for name in names]
        self.assertEqual(benchmd.CHEXPERT_LABELS, upstream_labels)
        np.testing.assert_array_equal(benchmd.CHEXPERT_LABELS_IDX, upstream_indices)
        self.assertEqual(benchmd.LABELS, names)
        self.assertEqual(upstream_indices, [8, 2, 6, 5, 10])
        self.assertEqual(benchmd.UPSTREAM_COMMIT, '2d1fe92290c65b685ad524b2f3c42306c704e212')
        self.assertEqual(benchmd.UPSTREAM_SOURCE, 'src/datasets/chest_xray/chexpert.py')
        calls = [node for node in ast.walk(upstream_class) if isinstance(node, ast.Call)]
        self.assertTrue(any(isinstance(call.func, ast.Attribute) and call.func.attr == 'maximum'
                            and isinstance(call.args[1], ast.Constant) and call.args[1].value == 0 for call in calls
                            if len(call.args) > 1))
        self.assertTrue(any(keyword.arg == 'filling_values' and isinstance(keyword.value, ast.Constant)
                            and keyword.value.value == 0 for call in calls for keyword in call.keywords))
        self.assertIn('Copyright (c) 2021 Alex Tamkin', (ROOT / 'third_party/benchmd/LICENSE').read_text())
        self.assertIs(vlm_data.LABELS, benchmd.LABELS)


class HarmonizationTests(unittest.TestCase):
    def test_alias_column_permutations_values_counts_and_duplicate_index(self):
        raw = [np.nan, -1, 0, 1, '-1', '0', '1']
        mapping = {name: name for name in benchmd.LABELS}
        mapping['Pleural Effusion'] = 'Pleural effusion'
        index = pd.Index([9, 2, 9, -5, 8, 100, 0], name='source_row')
        table = pd.DataFrame({mapping[name]: np.roll(np.asarray(raw, dtype=object), j)
                              for j, name in enumerate(benchmd.LABELS)}, index=index)
        # Extra columns do not alter the five-finding interpretation or need to be valid labels.
        table['Pneumothorax'] = 'not part of this task'
        expected = pd.DataFrame({name: pd.to_numeric(table[mapping[name]]).eq(1).astype(np.int8)
                                 for name in benchmd.LABELS}, index=index)
        expected_counts = {name: {'uncertain_to_zero': 2, 'unmentioned_to_zero': 1} for name in benchmd.LABELS}
        for columns in permutations(mapping.values()):
            result, counts = vlm_data.harmonize_labels(table[list(columns) + ['Pneumothorax']], mapping)
            pd.testing.assert_frame_equal(result, expected)
            self.assertEqual(counts, expected_counts)

    def test_empty_and_multiindex_frames_preserve_shape_index_and_dtype(self):
        index = pd.MultiIndex.from_tuples([('b', 2), ('a', 0)], names=['patient', 'row'])
        table = pd.DataFrame({name: [-1, 1] for name in benchmd.LABELS}, index=index)
        result, _ = vlm_data.harmonize_labels(table)
        pd.testing.assert_index_equal(result.index, index)
        self.assertTrue((result.dtypes == np.int8).all())
        np.testing.assert_array_equal(result.to_numpy(), [[0] * 5, [1] * 5])
        empty, counts = vlm_data.harmonize_labels(table.iloc[:0])
        pd.testing.assert_index_equal(empty.index, index[:0])
        self.assertEqual(empty.shape, (0, 5))
        self.assertTrue((empty.dtypes == np.int8).all())
        self.assertTrue(all(item == {'uncertain_to_zero': 0, 'unmentioned_to_zero': 0} for item in counts.values()))

    def test_invalid_values_and_missing_source_columns_fail(self):
        table = pd.DataFrame({name: [0, 1] for name in benchmd.LABELS})
        for value in [2, -2, .5, np.inf, -np.inf, 'invalid']:
            with self.subTest(value=value):
                changed = table.astype(object)
                changed.loc[0, 'Edema'] = value
                with self.assertRaises(ValueError):
                    vlm_data.harmonize_labels(changed)
        with self.assertRaisesRegex(ValueError, 'Required label columns absent'):
            vlm_data.harmonize_labels(table.drop(columns='Consolidation'))
        with self.assertRaises(KeyError):
            vlm_data.harmonize_labels(table, {'Atelectasis': 'Atelectasis'})

    def test_all_three_builders_use_the_live_benchmd_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = {name: [1 if name == 'Edema' else -1] for name in benchmd.LABELS}
            mimic = root / 'mimic'
            (mimic / 'files').mkdir(parents=True)
            (mimic / 'files/image_m.jpg').touch()
            identity = {'dicom_id': ['image_m'], 'subject_id': ['1'], 'study_id': ['11']}
            pd.DataFrame(identity | {'split': ['train']}).to_csv(mimic / 'mimic-cxr-2.0.0-split.csv.gz', index=False)
            pd.DataFrame(identity | {'ViewPosition': ['AP']}).to_csv(mimic / 'mimic-cxr-2.0.0-metadata.csv.gz', index=False)
            pd.DataFrame({'subject_id': ['1'], 'study_id': ['11']} | labels).to_csv(mimic / 'mimic-cxr-2.0.0-chexpert.csv.gz', index=False)
            chexpert = root / 'chexpert'
            image = chexpert / 'CheXpert/test/patient1/study1/view1_frontal.jpg'
            image.parent.mkdir(parents=True)
            image.touch()
            pd.DataFrame({'Study': ['CheXpert-v1.0/test/patient1/study1']} | labels).to_csv(chexpert / 'groundtruth.csv', index=False)
            pd.DataFrame({'Path': ['CheXpert-v1.0/test/patient1/study1/view1_frontal.jpg'], 'Frontal/Lateral': ['Frontal']}).to_csv(chexpert / 'test_image_index.csv', index=False)
            vindr = root / 'vindr'
            (vindr / 'annotations').mkdir(parents=True)
            (vindr / 'test').mkdir()
            (vindr / 'test/image_v.dicom').touch()
            vindr_labels = {('Pleural effusion' if name == 'Pleural Effusion' else name): values for name, values in labels.items()}
            pd.DataFrame({'image_id': ['image_v']} | vindr_labels).to_csv(vindr / 'annotations/image_labels_test.csv', index=False)
            with patch.object(benchmd, 'harmonize_labels', wraps=benchmd.harmonize_labels) as live, \
                    patch.object(vlm_data, 'read_vindr_demographics', return_value={'age': None, 'sex': None}):
                actual = [vlm_data.make_mimic(mimic)[0], vlm_data.make_chexpert(chexpert)[0], vlm_data.make_vindr(vindr)[0]]
            self.assertEqual(live.call_count, 3)
            for result in actual:
                np.testing.assert_array_equal(result[benchmd.LABELS].to_numpy(), [[0, 0, 0, 1, 0]])
            self.assertEqual(live.call_args_list[2].args[1]['Pleural Effusion'], 'Pleural effusion')
            with patch.object(benchmd.np, 'maximum', wraps=np.maximum) as u_zero:
                vlm_data.harmonize_labels(pd.DataFrame(labels))
            u_zero.assert_called_once()


if __name__ == '__main__':
    unittest.main()
