"""Task-local dependencies and caches; never modifies a global environment."""
import os
import sys
import json
import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / 'work' / 'python_deps'
if DEPS.exists():
    sys.path.insert(0, str(DEPS))
os.environ.setdefault('HF_HOME', str(ROOT / 'work' / 'hf_cache'))
os.environ.setdefault('TORCH_HOME', str(ROOT / 'work' / 'torch_cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

MODEL_ID = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
MODEL_REVISION = '9f341de24bfb00180f1b847274256e9b65a3a32e'
TEXT_MODEL_ID = 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract'
TEXT_REVISION = 'd673b8835373c6fa116d6d8006b33d48734e305d'
EXPECTED_MODEL_FILES = {
    'open_clip_config.json': '9a41f334a8c444678772c0ebb9ab854c97ab350bced3a17b803e258d39c23dc0',
    'open_clip_pytorch_model.bin': '52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be',
}


@lru_cache(maxsize=32)
def _sha256_cached(path, size, modified_ns):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_sha256(path):
    path = Path(path).resolve()
    info = path.stat()
    return _sha256_cached(str(path), info.st_size, info.st_mtime_ns)


def _pinned_file(repo, revision, filename):
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo, filename, revision=revision, local_files_only=True))
    except Exception:
        return Path(hf_hub_download(repo, filename, revision=revision))


def load_biomedclip_base(device='cuda'):
    """Load the exact released image/text weights, never a moving hub branch."""
    import open_clip
    files = {name: _pinned_file(MODEL_ID, MODEL_REVISION, name) for name in EXPECTED_MODEL_FILES}
    digests = {name: artifact_sha256(path) for name, path in files.items()}
    for name, digest in digests.items():
        if digest != EXPECTED_MODEL_FILES[name]:
            raise ValueError(f'Pinned BiomedCLIP file digest mismatch: {name}')
    text_files = {name: _pinned_file(TEXT_MODEL_ID, TEXT_REVISION, name)
                  for name in ('config.json', 'tokenizer_config.json', 'vocab.txt')}
    config = json.loads(files['open_clip_config.json'].read_text(encoding='utf-8'))
    architecture = config['model_cfg']
    text_snapshot = str(text_files['config.json'].parent)
    architecture['text_cfg']['hf_model_name'] = text_snapshot
    architecture['text_cfg']['hf_tokenizer_name'] = text_snapshot
    model_name = 'course_biomedclip_' + MODEL_REVISION
    config_path = ROOT / 'work' / 'model_configs' / (model_name + '.json')
    config_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(architecture, indent=2)
    if not config_path.exists() or config_path.read_text(encoding='utf-8') != serialized:
        config_path.write_text(serialized, encoding='utf-8')
    open_clip.add_model_config(config_path)
    settings = config['preprocess_cfg']
    model, preprocess = open_clip.create_model_from_pretrained(
        model_name, pretrained=str(files['open_clip_pytorch_model.bin']),
        device=device, image_mean=settings['mean'], image_std=settings['std'],
        image_interpolation='bicubic', image_resize_mode='shortest', pretrained_hf=False)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.loader_provenance = {
        'model_id': MODEL_ID, 'revision': MODEL_REVISION, 'files_sha256': digests,
        'text_model_id': TEXT_MODEL_ID, 'text_revision': TEXT_REVISION,
        'text_files_sha256': {name: artifact_sha256(path) for name, path in text_files.items()},
        'open_clip_version': str(open_clip.__version__), 'checkpoint': None,
    }
    return model, preprocess, tokenizer


def load_biomedclip(device='cuda', checkpoint=None):
    """Return (model, preprocess, tokenizer), optionally with learned adapters.

    ``model.loader_provenance`` records pinned source revisions/file hashes and
    the contrastive checkpoint SHA256 for feature-cache/run fingerprints.
    """
    if checkpoint is None:
        return load_biomedclip_base(device)
    from continue_pretrain import load_pretrained_checkpoint
    model, preprocess, tokenizer, criterion, saved = load_pretrained_checkpoint(checkpoint, device=device)
    model.loader_provenance = dict(model.loader_provenance,
                                  checkpoint=str(Path(checkpoint).resolve()),
                                  checkpoint_sha256=artifact_sha256(checkpoint),
                                  checkpoint_epoch=saved['epoch'],
                                  contrastive_temperature=float(criterion.temperature.detach().cpu()))
    return model, preprocess, tokenizer

if __name__ == '__main__':
    import json
    import torch
    model, preprocess, tokenizer = load_biomedclip()
    model.eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        image = model.encode_image(torch.zeros(1, 3, 224, 224, device='cuda'), normalize=True)
        text = model.encode_text(tokenizer(['a chest x-ray with edema'], context_length=256).cuda(), normalize=True)
    print(json.dumps({'model': MODEL_ID, 'image_shape': list(image.shape), 'text_shape': list(text.shape), 'finite': bool(torch.isfinite(image).all() and torch.isfinite(text).all()), 'preprocess': str(preprocess)}, indent=2))
