"""Wait for local MIMIC verification, then execute the recorded full project plan.

This is a task-local worker, not a recurring automation. It never trains on an
incomplete download and never chooses model settings using external labels.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve().parent
WORK = ROOT / 'work' / 'full_project'
OUT = ROOT / 'runs' / 'full_results'
DOWNLOAD = ROOT / 'work' / 'download_verification'
DATA = ROOT / 'data' / 'raw'
PYTHON = Path(sys.executable)
METHODS = ['resnet50', 'densenet121', 'convnext_tiny', 'vit', 'swin_t', 'vlm_lora']
FRACTIONS = [.01, .1, 1.]

def utc():
    return datetime.now(timezone.utc).isoformat()

def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def fraction_name(value):
    return format(value, 'g').replace('.', 'p')

def process_alive(pid):
    if not pid:
        return False
    if os.name != 'nt':
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        if ctypes.get_last_error() == 87:
            return False
        raise RuntimeError('Cannot safely determine whether the previous child process is alive.')
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise OSError(ctypes.get_last_error())
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)

def code_fingerprints():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(CODE.glob('*.py'))}

def command(script, *args):
    return [str(PYTHON), '-u', str(CODE / script), *[str(a) for a in args]]


def configure_paths(args):
    """Resolve CLI paths before constructing subprocess commands or run hashes."""
    global WORK, OUT, DOWNLOAD, DATA, PYTHON
    WORK = Path(args.work_dir).expanduser().resolve()
    OUT = Path(args.output_dir).expanduser().resolve()
    DOWNLOAD = Path(args.download_dir).expanduser().resolve()
    DATA = Path(args.data_root).expanduser().resolve()
    interpreter = shutil.which(str(args.python)) or str(args.python)
    PYTHON = Path(interpreter).expanduser().resolve()
    if not PYTHON.is_file():
        raise FileNotFoundError(f'Python interpreter not found: {PYTHON}')

def make_plan():
    manifests = WORK / 'manifests'
    source_manifest = manifests / 'all_manifest.csv'
    cache = WORK / 'image_cache'
    cached_manifest = cache / 'cached_manifest.csv'
    receipt = manifests / 'ready_for_cache.json'
    audit = manifests / 'data_audit.json'
    reports = manifests / 'paired_reports.csv'
    original_cache = WORK / 'features_original'
    continued_cache = WORK / 'features_continued'
    contrastive = OUT / 'contrastive_continuation'
    stages = []
    def add(name, cmd, outputs, resume_flag=None):
        stages.append({'id': name, 'command': cmd, 'expected_outputs': [str(p) for p in outputs],
                       'resume_flag': resume_flag})
    add('build_manifests', command('vlm_data.py', '--data-root', DATA,
                                  '--output-dir', manifests), [audit])
    add('verify_cohort', command('prepare_full_cohort.py', '--manifest-dir', manifests,
        '--download-status', DOWNLOAD / 'status.json',
        '--download-validation', DOWNLOAD / 'download_validation.json',
        '--output', source_manifest, '--receipt', receipt), [source_manifest, receipt])
    add('cache_verified_images', command('image_cache.py', '--manifest', source_manifest,
        '--verification', receipt, '--output-dir', cache, '--resume'),
        [cache / 'completed.json', cached_manifest])
    add('pair_real_reports', command('make_report_manifest.py', '--manifest', cached_manifest,
        '--report-archive', DATA / 'mimic' / 'mimic-cxr-reports.zip', '--output', reports),
        [reports, reports.with_suffix('.csv.provenance.json')])
    def extract_stage(name, feature_cache, checkpoint=None):
        cmd = command('run_experiments.py', 'extract', '--manifest', cached_manifest,
                      '--cache', feature_cache, '--audit', audit, '--batch-size', 128, '--workers', 4)
        if checkpoint: cmd += ['--checkpoint', str(checkpoint)]
        add(name, cmd, [feature_cache / 'metadata.json', feature_cache / 'completed.json'])
    def probe_stage(name, feature_cache, destination):
        add(name, command('run_experiments.py', 'probe', '--manifest', cached_manifest,
            '--cache', feature_cache, '--audit', audit, '--output', destination,
            '--epochs', 100, '--patience', 20, '--lr', .003, '--seed', 42,
            '--subset-seed', 42, '--bootstrap', 1000, '--defer-external'),
            [destination / 'trained.json'])
    extract_stage('extract_original_vlm', original_cache)
    probe_stage('train_original_probes', original_cache, OUT / 'vlm_original')
    for fraction in FRACTIONS:
        for method in METHODS:
            destination = OUT / 'image_models' / method / ('fraction_' + fraction_name(fraction))
            add(f'train_{method}_{fraction_name(fraction)}',
                command('train_image_models.py', '--method', method, '--fraction', fraction,
                    '--manifest', cached_manifest, '--audit', audit, '--output', destination,
                    '--epochs', 50, '--patience', 7, '--batch-size', 32, '--workers', 4,
                    '--lr', .0001, '--weight-decay', .01, '--seed', 42,
                    '--subset-seed', 42, '--bootstrap', 1000, '--defer-external'),
                [destination / 'trained.json'], '--resume')
    add('contrastive_continuation',
        command('continue_pretrain.py', '--manifest', reports,
                '--official-split-csv', DATA / 'mimic' / 'mimic-cxr-2.0.0-split.csv.gz',
                '--output-dir', contrastive, '--epochs', 3, '--batch-size', 32,
                '--workers', 4, '--rank', 8, '--alpha', 16, '--learning-rate', .0001,
                '--weight-decay', .01, '--seed', 42),
        [contrastive / 'completed.json', contrastive / 'best.pt'], '--resume')
    extract_stage('extract_continued_vlm', continued_cache, contrastive / 'best.pt')
    probe_stage('train_continued_probes', continued_cache, OUT / 'vlm_continued')
    # No external label-driven selection happens before every fitting stage ends.
    for tag, feature_cache in [('original', original_cache), ('continued', continued_cache)]:
        destination = OUT / ('vlm_' + tag)
        add('evaluate_' + tag + '_vlm', command('run_experiments.py', 'evaluate',
            '--manifest', cached_manifest, '--cache', feature_cache, '--audit', audit,
            '--output', destination, '--seed', 42, '--subset-seed', 42, '--bootstrap', 1000),
            [destination / 'results.json', destination / 'completed.json'])
    for fraction in FRACTIONS:
        for method in METHODS:
            destination = OUT / 'image_models' / method / ('fraction_' + fraction_name(fraction))
            add(f'evaluate_{method}_{fraction_name(fraction)}',
                command('train_image_models.py', '--evaluate-only', '--output', destination,
                        '--manifest', cached_manifest, '--bootstrap', 1000),
                [destination / 'completed.json', destination / 'results.json'])
    add('explanations', command('explain_full_models.py', '--manifest', cached_manifest,
        '--results-root', OUT, '--original-features', original_cache,
        '--continued-features', continued_cache, '--contrastive-checkpoint', contrastive / 'best.pt'),
        [OUT / 'explanations' / 'completed.json'])
    add('analyze_and_audit_results', command('analyze_full_results.py',
        '--manifest', cached_manifest, '--results-root', OUT,
        '--plan', OUT / 'plan.json', '--bootstrap', 1000),
        [OUT / 'analysis' / 'completed.json', OUT / 'analysis' / 'EXPERIMENT_REPORT.txt'])
    return {
        'schema_version': 1,
        'purpose': 'Full project experiments after verified downloads, including user-requested extra CNN/Transformer baselines',
        'models': {'cnn': ['ResNet-50', 'DenseNet-121', 'ConvNeXt-Tiny'],
                   'transformer': ['ViT-B/16', 'Swin-T'],
                   'vlm': ['BiomedCLIP zero-shot', 'BiomedCLIP frozen linear probe',
                           'BiomedCLIP visual LoRA', 'image/text LoRA symmetric InfoNCE continuation',
                           'continued BiomedCLIP zero-shot and linear probe']},
        'trainable_fits': 25, 'labeled_fractions': FRACTIONS,
        'fraction_unit': 'nested official-training patients; all retained images of selected patients',
        'subset_seed': 42, 'optimization_seed': 42,
        'labels': ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion'],
        'cohort_policy': 'Official patient-separated MIMIC train/validate/test; frontal-only (MIMIC AP/PA, VinDr PA, CheXpert frontal with AP/PA unavailable); external test labels never used for fitting or checkpoint/prompt selection.',
        'image_policy': 'Shared bicubic shortest-edge resize 224 and center crop 224; checkpoint-specific normalization; no augmentation. Lossless uint8 RGB cache.',
        'selection': 'Image/probe checkpoints: MIMIC validation five-label study macro AUROC. Contrastive checkpoint: validation InfoNCE loss, with zero-shot AUROC tracked.',
        'uncertainty': '1000 evaluation bootstraps clustered by patient where available; image-level for VinDr. One training seed.',
        'known_limitation': 'VinDr official test has zero edema-positive cases: strict five-label macro undefined; retain valid per-label metrics and fixed four-label supplement on every dataset.',
        'external_evaluation_policy': 'All fitting stages finish before frozen external evaluation; these reused cohorts remain exploratory.',
        'resource_policy': 'Single GPU model at a time; checkpoint resume; no cloud compute; preserve original raw datasets.',
        'paths': {'manifest': str(cached_manifest), 'audit': str(audit),
                  'original_features': str(original_cache), 'continued_features': str(continued_cache),
                  'contrastive_checkpoint': str(contrastive / 'best.pt')},
        'stages': stages,
    }

@contextmanager
def lock():
    WORK.mkdir(parents=True, exist_ok=True)
    handle = (WORK / 'pipeline.lock').open('a+b')
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0: handle.write(b'1'); handle.flush()
    handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError('A full-project worker is already active.')
    try: yield
    finally: handle.close()

@contextmanager
def keep_system_awake():
    """Prevent idle sleep for this worker only; restore the normal policy on exit."""
    active = False
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
        kernel.SetThreadExecutionState.restype = ctypes.c_uint
        active = bool(kernel.SetThreadExecutionState(0x80000001))
    try:
        yield active
    finally:
        if active:
            kernel.SetThreadExecutionState(0x80000000)

def wait_downloads(state, once=False):
    while True:
        source = DOWNLOAD / 'status.json'
        info = read_json(source) if source.exists() else {}
        state.update(status='waiting_for_verified_downloads', download_state=info.get('status', 'not_found'),
                     download_progress=info.get('progress'), updated_utc=utc())
        write_json(OUT / 'pipeline_status.json', state)
        if info.get('status') == 'complete':
            validation = read_json(DOWNLOAD / 'download_validation.json')
            if validation.get('status') != 'passed':
                raise RuntimeError('Download status is complete but validation did not pass.')
            recorded_root = validation.get('data_root') or info.get('destination')
            if recorded_root and Path(recorded_root).resolve() != (DATA / 'mimic').resolve():
                raise RuntimeError('Verification belongs to a different MIMIC data directory. Run verify_local_data.py for --data-root/mimic.')
            state['download_validation_sha256'] = hashlib.sha256(
                (DOWNLOAD / 'download_validation.json').read_bytes()).hexdigest()
            return True
        if info.get('status') == 'failed':
            raise RuntimeError('Download verification/transfer failed. Training was not started.')
        if once: return False
        time.sleep(30)

def execute_stage(stage, state, plan_digest, resume=False):
    name = stage['id']; state_dir = WORK / 'stages'; state_dir.mkdir(parents=True, exist_ok=True)
    marker = state_dir / (name + '.json')
    if marker.exists():
        old = read_json(marker)
        if old.get('status') == 'complete' and old.get('plan_sha256') == plan_digest:
            if all(Path(p).is_file() for p in stage['expected_outputs']):
                return
    for directory in (WORK, OUT):
        if shutil.disk_usage(directory).free < 8 * 1024**3:
            raise RuntimeError(f'Less than 8 GiB free on the work/output drive for {directory}; paused before another stage.')
    previous_attempts = read_json(marker).get('attempts', 0) if marker.exists() else 0
    cmd = list(stage['command'])
    if stage.get('resume_flag') and (resume or previous_attempts):
        # Components accept --resume only when a compatible output exists.
        out_flag = '--output' if '--output' in cmd else '--output-dir'
        destination = Path(cmd[cmd.index(out_flag) + 1])
        if (destination / 'last.pt').exists() or (destination / 'protocol.json').exists() or (destination / 'config.json').exists():
            cmd.append(stage['resume_flag'])
    attempt = previous_attempts + 1
    log = WORK / 'logs' / f'{name}_attempt{attempt}.log'; log.parent.mkdir(parents=True, exist_ok=True)
    entry = {'status': 'running', 'stage': name, 'attempts': attempt,
             'plan_sha256': plan_digest, 'command': cmd, 'started_utc': utc(), 'log': str(log)}
    write_json(marker, entry)
    environment = os.environ.copy()
    environment['PYTHONUNBUFFERED'] = '1'
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with log.open('wb') as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, cwd=ROOT, env=environment, creationflags=flags)
        state.update(status='running', active_stage=name, active_pid=child.pid,
                     active_log=str(log), updated_utc=utc())
        write_json(OUT / 'pipeline_status.json', state)
        while child.poll() is None:
            time.sleep(15)
            state['updated_utc'] = utc()
            write_json(OUT / 'pipeline_status.json', state)
        entry.update(exit_code=child.returncode, finished_utc=utc())
    if child.returncode != 0:
        entry['status'] = 'failed'; write_json(marker, entry)
        raise RuntimeError(f'{name} exited {child.returncode}; see {log}')
    missing = [p for p in stage['expected_outputs'] if not Path(p).is_file()]
    if missing:
        entry.update(status='failed', missing_outputs=missing); write_json(marker, entry)
        raise RuntimeError(f'{name} exited successfully but did not create its required outputs.')
    entry['status'] = 'complete'; write_json(marker, entry)
    state.setdefault('completed_stages', [])
    if name not in state['completed_stages']: state['completed_stages'].append(name)
    state.update(active_pid=None, updated_utc=utc())
    write_json(OUT / 'pipeline_status.json', state)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=DATA, help='Directory containing mimic/, chexpert/, and vindr/.')
    p.add_argument('--work-dir', type=Path, default=WORK, help='Generated caches, stage receipts and logs.')
    p.add_argument('--output-dir', type=Path, default=OUT, help='Generated model checkpoints and full experiment results.')
    p.add_argument('--download-dir', type=Path, default=DOWNLOAD, help='status.json and download_validation.json from verify_local_data.py.')
    p.add_argument('--python', default=sys.executable, help='Interpreter for all subprocess stages; defaults to the current interpreter.')
    p.add_argument('--plan-only', '--write-plan', action='store_true', help='Write the plan and exit without checking data or training.')
    p.add_argument('--check-ready-once', action='store_true', help='Inspect verification once and exit without running any experiment stage.')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    configure_paths(args)
    plan = make_plan(); plan_digest = hash_json(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / 'plan.json'
    if plan_path.exists() and hash_json(read_json(plan_path)) != plan_digest:
        raise RuntimeError('Saved scientific plan differs. Record a deliberate new run instead of silently replacing it.')
    write_json(plan_path, plan)
    if args.plan_only:
        print(json.dumps({'plan_sha256': plan_digest, 'stages': len(plan['stages']),
                          'trainable_fits': plan['trainable_fits'], 'plan': str(plan_path)}, indent=2))
        return 0
    with lock(), keep_system_awake() as sleep_inhibited:
        previous = read_json(OUT / 'pipeline_status.json') if (OUT / 'pipeline_status.json').exists() else {}
        if previous and previous.get('plan_sha256') not in (None, plan_digest):
            raise RuntimeError('Existing execution state belongs to a different plan.')
        if process_alive(previous.get('active_pid')):
            raise RuntimeError('The previous experiment child is still running. Refusing a duplicate GPU job.')
        code_hashes = code_fingerprints()
        code_record = OUT / 'source_code_sha256.json'
        if code_record.exists() and read_json(code_record) != code_hashes:
            raise RuntimeError('Code changed since this execution was frozen; inspect and record a deliberate revision before resuming.')
        if not args.check_ready_once:
            write_json(code_record, code_hashes)
        state = {'started_utc': previous.get('started_utc', utc()), 'worker_pid': os.getpid(),
                 'plan_sha256': plan_digest, 'planned_stages': len(plan['stages']),
                 'trainable_fits': plan['trainable_fits'],
                 'idle_system_sleep_inhibited': sleep_inhibited,
                 'completed_stages': previous.get('completed_stages', []),
                 'active_pid': None}
        try:
            if not wait_downloads(state, args.check_ready_once): return 0
            if args.check_ready_once:
                state.update(status='ready', updated_utc=utc())
                write_json(OUT / 'pipeline_status.json', state)
                print(json.dumps({'status': 'ready', 'plan': str(plan_path), 'training_started': False}))
                return 0
            if code_fingerprints() != code_hashes:
                raise RuntimeError('Source code changed while waiting for downloads; inspect before starting experiments.')
            for stage in plan['stages']:
                execute_stage(stage, state, plan_digest, resume=args.resume)
            state.update(status='complete', active_pid=None, active_stage=None, completed_utc=utc())
            write_json(OUT / 'pipeline_status.json', state)
            return 0
        except BaseException as error:
            state.update(status='failed', error=f'{type(error).__name__}: {error}', updated_utc=utc(),
                         note='Do not launch duplicate workers while active_pid is alive. Resume only after inspecting the recorded failure.')
            write_json(OUT / 'pipeline_status.json', state)
            raise

if __name__ == '__main__':
    sys.exit(main())
