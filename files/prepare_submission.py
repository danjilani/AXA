"""Copy the final comparison's reviewable evidence into the tracked submission folder.

Run from files: python prepare_submission.py. Does not generate threads, rejudge
outputs, change scores, read credentials, or copy model databases/environments.
"""
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
SOURCE = BASE / 'evaluation_results/comparison-full-manual-review'
DESTINATION = REPO / 'submission/comparison'
ROOT_FILES = ('plan.json', 'summary.json', 'summary.md', 'usage_summary.json',
              'usage_summary.md', 'usage_trials.csv', 'judge_model_calls.jsonl')
CASE_FILES = ('evidence.json', 'reference_score.json')
TRIAL_FILES = ('generation.json', 'comparison.json', 'score.json', 'retained_score.json',
               'state.json', 'thread.md', 'manual_review.md', 'usage.jsonl',
               'model_calls.jsonl', 'error.json', 'validation_errors.jsonl', 'provenance.json')


def prepare(source=SOURCE, destination=DESTINATION):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not destination.is_relative_to(REPO.resolve()):
        raise ValueError('Submission destination must be inside this repository.')
    summary = json.loads((source / 'summary.json').read_text(encoding='utf-8'))
    selected = [source / name for name in ROOT_FILES]
    for case in summary['reference']['case_scores']:
        selected.extend(source / case / name for name in CASE_FILES)
    for row in summary['attempts']:
        folder = source / row['case'] / row['system'] / str(row['attempt'])
        selected.extend(folder / name for name in TRIAL_FILES)
    for path in dict.fromkeys(selected):
        if path.is_file():
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    tests = BASE / 'evaluation_results/final-submission-tests.xml'
    if tests.exists():
        shutil.copy2(tests, destination.parent / 'offline-tests.xml')
    manifest = {'description': 'Byte-for-byte selected artifacts from the final comparison; no new inference.',
                'source_run': source.name, 'files': {}}
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            manifest['files'][str(path.relative_to(destination.parent)).replace('\\', '/')] = {
                'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    copied_tests = destination.parent / 'offline-tests.xml'
    if copied_tests.exists():
        manifest['files']['offline-tests.xml'] = {'bytes': copied_tests.stat().st_size,
            'sha256': hashlib.sha256(copied_tests.read_bytes()).hexdigest()}
    (destination.parent / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Prepared {len(manifest["files"])} evidence files in {destination}')


if __name__ == '__main__':
    prepare()
