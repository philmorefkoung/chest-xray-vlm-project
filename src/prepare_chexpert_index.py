"""Build the test image/view index from official CheXpert filenames.

Only explicit *_frontal.jpg and *_lateral.jpg suffixes determine the view.
Every image is joined to an official groundtruth.csv Study; no label is used
to infer a view. This command does not download or redistribute dataset files.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re


def canonical(value):
    return re.sub(r'^CheXpert(?:-v1\.0(?:-small)?)?/', '', value.replace('\\', '/')).strip('/')


def build_index(data_root, output=None):
    root = Path(data_root).expanduser().resolve()
    output = Path(output) if output else root / 'test_image_index.csv'
    with (root / 'groundtruth.csv').open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if 'Study' not in (reader.fieldnames or []):
            raise ValueError('Official groundtruth.csv must contain a Study column')
        studies = [canonical(row['Study']) for row in reader]
    if not studies or len(studies) != len(set(studies)):
        raise ValueError('Official groundtruth studies are empty or duplicated')
    studies = set(studies)
    folders = [root / name / 'test' for name in ('CheXpert', 'CheXpert-v1.0')]
    folders = [folder for folder in folders if folder.is_dir()]
    if len(folders) != 1:
        raise ValueError('Expected one test image tree: CheXpert/test or CheXpert-v1.0/test')
    rows = []
    seen_studies = set()
    for path in sorted(folders[0].rglob('*.jpg')):
        relative = path.relative_to(folders[0].parent).as_posix()
        study = relative.rsplit('/', 1)[0]
        if study not in studies:
            raise ValueError(f'Test image has no official study groundtruth: {relative}')
        if path.name.endswith('_frontal.jpg'):
            view = 'Frontal'
        elif path.name.endswith('_lateral.jpg'):
            view = 'Lateral'
        else:
            raise ValueError(f'Cannot identify view from official filename: {relative}')
        rows.append({'Path': 'CheXpert-v1.0/' + relative, 'Frontal/Lateral': view})
        seen_studies.add(study)
    if seen_studies != studies:
        raise ValueError(f'Missing test images for {len(studies - seen_studies)} groundtruth studies')
    if output.exists():
        with output.open(newline='', encoding='utf-8-sig') as handle:
            existing = list(csv.DictReader(handle))
        normalize = lambda data: sorted((canonical(row['Path']), row['Frontal/Lateral']) for row in data)
        if normalize(existing) != normalize(rows):
            raise ValueError('Existing index differs; inspect it before choosing a new --output path')
        return rows
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['Path', 'Frontal/Lateral'])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='CheXpert directory containing groundtruth.csv.')
    parser.add_argument('--output', type=Path, help='Default: DATA_ROOT/test_image_index.csv')
    args = parser.parse_args(argv)
    rows = build_index(args.data_root, args.output)
    print(json.dumps({'images': len(rows), 'frontal': sum(row['Frontal/Lateral'] == 'Frontal' for row in rows),
                      'output': str(args.output or args.data_root / 'test_image_index.csv')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
