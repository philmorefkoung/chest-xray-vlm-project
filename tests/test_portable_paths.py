"""CPU-only preparation/path tests; fixtures contain no real medical records."""
import argparse
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import prepare_chexpert_index as chexpert
import run_full_project as pipeline
import verify_local_data as verifier


class PortableRunnerTests(unittest.TestCase):
    def setUp(self):
        self.previous = {name: getattr(pipeline, name) for name in ('WORK', 'OUT', 'DOWNLOAD', 'DATA', 'PYTHON')}

    def tearDown(self):
        for name, value in self.previous.items():
            setattr(pipeline, name, value)

    def arguments(self, root):
        return ['--data-root', str(root / 'data'), '--work-dir', str(root / 'work'),
                '--output-dir', str(root / 'out'), '--download-dir', str(root / 'verification')]

    def test_custom_paths_and_current_interpreter_propagate_to_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(pipeline, 'wait_downloads') as wait, patch.object(pipeline, 'execute_stage') as execute, redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.main(self.arguments(root) + ['--plan-only']), 0)
            wait.assert_not_called()
            execute.assert_not_called()
            plan = json.loads((root / 'out' / 'plan.json').read_text())
            self.assertEqual(plan['trainable_fits'], 25)
            self.assertEqual(len(plan['stages']), 49)
            for stage in plan['stages']:
                self.assertEqual(Path(stage['command'][0]), Path(sys.executable).resolve())
                self.assertTrue(Path(stage['command'][2]).is_relative_to(ROOT / 'src'))
                for output in stage['expected_outputs']:
                    self.assertTrue(Path(output).is_relative_to(root))
            self.assertIn(str((root / 'data').resolve()), plan['stages'][0]['command'])
            self.assertIn(str((root / 'verification' / 'status.json').resolve()), plan['stages'][1]['command'])

    def test_ready_check_never_runs_experiments_even_when_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verified = root / 'verification'
            verified.mkdir()
            (verified / 'status.json').write_text(json.dumps({'status': 'complete'}))
            (verified / 'download_validation.json').write_text(json.dumps({
                'status': 'passed', 'data_root': str(root / 'data' / 'mimic')}))
            with patch.object(pipeline, 'execute_stage') as execute, redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.main(self.arguments(root) + ['--check-ready-once']), 0)
            execute.assert_not_called()
            state = json.loads((root / 'out' / 'pipeline_status.json').read_text())
            self.assertEqual(state['status'], 'ready')
            self.assertFalse((root / 'out' / 'source_code_sha256.json').exists())

    def test_receipt_for_different_data_root_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verified = root / 'verification'
            verified.mkdir()
            (verified / 'status.json').write_text(json.dumps({'status': 'complete'}))
            (verified / 'download_validation.json').write_text(json.dumps({'status': 'passed', 'data_root': str(root / 'wrong')}))
            with patch.object(pipeline, 'execute_stage') as execute:
                with self.assertRaisesRegex(RuntimeError, 'different MIMIC'):
                    pipeline.main(self.arguments(root) + ['--check-ready-once'])
            execute.assert_not_called()


class OfflinePreparationTests(unittest.TestCase):
    def fixture(self, root):
        files = {}
        for index in range(2):
            path = root / f'files/p10/p100/s{index}/image-{index}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f'Synthetic checksum fixture {index}; not an image.'.encode())
            files[path.relative_to(root).as_posix()] = path
        total = sum(path.stat().st_size for path in files.values())
        for filename in verifier.REQUIRED_METADATA:
            path = root / filename
            path.write_bytes(gzip.compress(b'column\nsynthetic-only\n', mtime=0))
            files[filename] = path
        archive = root / 'mimic-cxr-reports.zip'
        with zipfile.ZipFile(archive, 'w') as package:
            package.writestr('files/p10/p100/s0.txt', 'SYNTHETIC TEST TEXT, not a clinical report.')
        (root / 'SHA256SUMS.txt').write_text(''.join(f'{verifier.sha256(path)}  {name}\n' for name, path in files.items()))
        return {'EXPECTED_JPG_COUNT': 2, 'EXPECTED_JPG_BYTES': total,
                'REPORT_SHA256': verifier.sha256(archive), 'REPORT_TEXT_COUNT': 1}

    def test_offline_receipt_schema_success_and_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            constants = self.fixture(root)
            with patch.multiple(verifier, **constants):
                result = verifier.verify(root, root / 'receipts', sample_jpgs=2)
                self.assertEqual(result['status'], 'passed')
                self.assertEqual(result['jpg_inventory']['actual_count'], 2)
                self.assertEqual(result['jpg_inventory']['actual_bytes'], constants['EXPECTED_JPG_BYTES'])
                self.assertTrue(result['report_archive']['all_zip_member_crcs_pass'])
                self.assertEqual(result['jpg_hash_sample']['sample_size'], 2)
                self.assertEqual(len(result['metadata']), 3)
                self.assertEqual(json.loads((root / 'receipts' / 'status.json').read_text())['status'], 'complete')
                # Same-sized damage defeats inventory alone and must fail hashing.
                jpg = root / 'files/p10/p100/s0/image-0.jpg'
                jpg.write_bytes(b'!' * jpg.stat().st_size)
                failed = verifier.verify(root, root / 'receipts', sample_jpgs=2)
                self.assertEqual(failed['status'], 'failed')
                self.assertTrue(any('Sampled JPG SHA256 mismatch' in error for error in failed['failures']))
                self.assertEqual(json.loads((root / 'receipts' / 'status.json').read_text())['status'], 'failed')

    def test_missing_data_and_unsafe_checksum_path_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = verifier.verify(root / 'missing', root / 'receipts')
            self.assertEqual(result['status'], 'failed')
            constants = self.fixture(root)
            with (root / 'SHA256SUMS.txt').open('a') as handle:
                handle.write('0' * 64 + '  ../outside.csv.gz\n')
            with patch.multiple(verifier, **constants):
                result = verifier.verify(root, root / 'receipts', sample_jpgs=2)
            self.assertEqual(result['status'], 'failed')
            self.assertTrue(any('Unsafe path' in error for error in result['failures']))

    def test_chexpert_index_derives_views_and_rejects_unlabeled_or_unknown_view(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'groundtruth.csv').write_text('Study,Edema\nCheXpert-v1.0/test/patient001/study1,0\n')
            folder = root / 'CheXpert/test/patient001/study1'
            folder.mkdir(parents=True)
            for name in ('view1_frontal.jpg', 'view2_lateral.jpg'):
                (folder / name).write_bytes(b'synthetic filename fixture only')
            rows = chexpert.build_index(root)
            self.assertEqual([row['Frontal/Lateral'] for row in rows], ['Frontal', 'Lateral'])
            self.assertEqual(chexpert.build_index(root), rows)  # Identical index is idempotent.
            (folder / 'view3_unknown.jpg').write_bytes(b'synthetic')
            with self.assertRaisesRegex(ValueError, 'Cannot identify view'):
                chexpert.build_index(root)
            (folder / 'view3_unknown.jpg').unlink()
            unlabeled = root / 'CheXpert/test/patient002/study1'
            unlabeled.mkdir(parents=True)
            (unlabeled / 'view1_frontal.jpg').write_bytes(b'synthetic')
            with self.assertRaisesRegex(ValueError, 'no official study groundtruth'):
                chexpert.build_index(root)


if __name__ == '__main__':
    unittest.main()
