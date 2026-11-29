"""Score three independent AXA attempts per paper using embedding cosine similarity.

Run with --mode generate for 9 local-model trials without human revisions, or --mode existing
to select 3 result folders per paper. Defaults to the assistant-written codex_tweets
reference posts, which are comparison references, not verified author ground truth.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from langchain_openai import OpenAIEmbeddings
from utils.thread_display import post_body

BASE = Path(__file__).resolve().parent
PAPERS = {'peptic': ('PEPTIC', 'PEPTIC.md'),
          'vitamins': ('VITAMINS', 'VITAMINS.md'),
          'andromeda': ('ADROMEDA-SHOCK-2', 'ANDROMEDA-SHOCK-2.md')}
ATTEMPTS = 3


def preflight_server(endpoint, embedding_model, chat_model=None, timeout=10, opener=None):
    """Check connectivity and model names before launching an evaluation batch."""
    request = Request(endpoint.rstrip('/') + '/models', headers={'Authorization': 'Bearer ollama'})
    try:
        with (opener or urlopen)(request, timeout=timeout) as response:
            payload = json.load(response)
        available = {entry['id'].removesuffix(':latest') for entry in payload['data']}
    except Exception as error:
        raise ValueError(
            f'Cannot reach the model server at {endpoint}. Start Ollama (open the app '
            'or run "ollama serve" in another terminal), then retry. '
            f'Connectivity check: {type(error).__name__}: {error}'
        ) from error
    missing = [model for model in (embedding_model, chat_model)
               if model and model.removesuffix(':latest') not in available]
    if missing:
        raise ValueError(f'Models unavailable: {", ".join(missing)}. '
                         'Check "ollama list" and install/create the required aliases before retrying.')


def cosine_similarity(left, right):
    if not left or len(left) != len(right):
        raise ValueError('Embedding vectors must be nonempty and have equal dimensions.')
    if not all(math.isfinite(value) for value in [*left, *right]):
        raise ValueError('Embedding vectors contain non-finite values.')
    denominator = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(x * x for x in right))
    if denominator == 0:
        raise ValueError('Cannot score a zero-length embedding vector.')
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(left, right)) / denominator))


def pass_metrics(passed):
    """Observed any/all success for exactly three trials, not three different papers."""
    if len(passed) != ATTEMPTS:
        raise ValueError('pass@3 and pass^3 require exactly three attempts per paper.')
    return {'pass@3': int(any(passed)), 'pass^3': int(all(passed)),
            'successful_attempts': sum(passed), 'attempts': ATTEMPTS}


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_selected_post(folder, paper, post_index=1):
    """Validate provenance when available and select a 1-based post, never best-match cherry-pick."""
    if type(post_index) is not int or post_index < 1:
        raise ValueError('post_index must be a positive integer (1-based).')
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f'Result folder does not exist: {folder}')
    metadata_path = folder / 'run.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
    if metadata.get('status') == 'error':
        raise ValueError(f"Generation failed: {metadata.get('error', 'unknown error')}")
    if metadata.get('article') and metadata['article'] != paper:
        raise ValueError(f"Folder belongs to {metadata['article']}, not {paper}.")
    input_files = metadata.get('input_files', [])
    expected_directory = PAPERS[paper][0]
    if input_files and not any(expected_directory.casefold() in
                               str(path).replace('\\', '/').casefold().split('/') for path in input_files):
        raise ValueError(f'Input file metadata does not match {paper}.')
    state_path = folder / 'state.json'
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    if state.get('revision_count', 0) or state.get('human_feedback') or metadata.get('revision_count', 0):
        raise ValueError('Revised outputs are excluded from this unrevised evaluation.')
    if state.get('thread_posts'):
        posts = [post['text'] for post in state['thread_posts']]
    else:
        thread_path = folder / 'thread.md'
        posts = [post.strip() for post in thread_path.read_text(encoding='utf-8').split('\n\n') if post.strip()]
    if post_index > len(posts) or not isinstance(posts[post_index - 1], str) or not posts[post_index - 1].strip():
        raise ValueError(f'Post {post_index} is missing or empty (found {len(posts)} posts).')
    selected = post_body(posts[post_index - 1])
    if not selected:
        raise ValueError(f'Post {post_index} has no body text.')
    return selected, {
        'folder': str(folder), 'post_index': post_index,
        'paper_identity_verified': bool(metadata.get('article') or input_files),
        'revision_state_available': state_path.exists(),
        'generation_elapsed_seconds': metadata.get('elapsed_seconds'),
        'model': metadata.get('model'), 'generation_metadata': metadata}


def evaluate_paper(paper, reference, selections, embeddings, threshold):
    if not -1 <= threshold <= 1 or not math.isfinite(threshold):
        raise ValueError('Cosine threshold must be between -1 and 1.')
    if len(selections) != ATTEMPTS:
        raise ValueError('Supply exactly three attempt slots per paper; use null for a missing run.')
    if not reference.strip():
        raise ValueError('Reference post must not be empty.')
    attempts = []
    seen = set()
    reference_vector = None
    for number, selection in enumerate(selections, start=1):
        started = time.perf_counter()
        record = {'attempt': number, 'passed': False, 'similarity': None}
        try:
            if not selection or not selection.get('folder'):
                raise ValueError('Missing attempt: no results folder supplied.')
            record.update(folder=str(selection['folder']), post_index=selection.get('post_index', 1))
            if selection.get('generation_error'):
                raise ValueError(selection['generation_error'])
            folder = Path(selection['folder']).resolve()
            identity = str(folder).casefold()
            if identity in seen:
                raise ValueError('Duplicate results folder: independent trials require distinct runs.')
            seen.add(identity)
            text, provenance = load_selected_post(folder, paper, selection.get('post_index', 1))
            record.update(provenance, selected_post=text, output_sha256=digest(text))
            if reference_vector is None:
                reference_vector = embeddings.embed_documents([reference])[0]
            vector = embeddings.embed_documents([text])[0]
            similarity = cosine_similarity(reference_vector, vector)
            record.update(similarity=similarity, passed=similarity >= threshold)
        except Exception as error:
            # Do not drop failed trials from the denominator.
            record['error'] = f'{type(error).__name__}: {error}'
        record['scoring_elapsed_seconds'] = time.perf_counter() - started
        attempts.append(record)
    return {'paper': paper, 'reference_post': reference, 'reference_sha256': digest(reference),
            'threshold': threshold, 'trials': attempts,
            **pass_metrics([trial['passed'] for trial in attempts])}


def read_selections(manifest_path, default_post_index):
    manifest_path = Path(manifest_path).resolve()
    raw = json.loads(manifest_path.read_text(encoding='utf-8'))
    if set(raw) != set(PAPERS):
        raise ValueError('Results JSON must contain exactly peptic, vitamins, and andromeda.')
    selections = {}
    for paper in PAPERS:
        if not isinstance(raw[paper], list) or len(raw[paper]) != ATTEMPTS:
            raise ValueError(f'{paper} must have exactly three attempt slots.')
        selections[paper] = []
        for value in raw[paper]:
            entry = {'folder': value} if isinstance(value, str) else dict(value) if value else {}
            if entry.get('folder'):
                path = Path(entry['folder']).expanduser()
                entry['folder'] = str(path if path.is_absolute() else manifest_path.parent / path)
            entry.setdefault('post_index', default_post_index)
            selections[paper].append(entry)
    return selections


def prompt_selections(post_index):
    selections = {}
    for paper in PAPERS:
        print(f'\n{paper}: supply three distinct runs. Paths are relative to the current directory.')
        selections[paper] = []
        for attempt in range(1, ATTEMPTS + 1):
            folder = input(f'Attempt {attempt} folder (blank = failed/missing): ').strip().strip('"')
            selections[paper].append({'folder': str(Path(folder).expanduser()), 'post_index': post_index} if folder else {})
    return selections


def generate_trials(args, output):
    selections = {}
    for paper in PAPERS:
        selections[paper] = []
        for attempt in range(1, ATTEMPTS + 1):
            folder = output / 'runs' / paper / f'attempt_{attempt}'
            folder.mkdir(parents=True)
            entry = {'folder': str(folder), 'post_index': args.post_index}
            command = [sys.executable, '-B', str(BASE / 'run_local_trial.py'),
                       '--article', paper, '--model', args.model,
                       '--embedding-model', args.embedding_model, '--endpoint', args.endpoint,
                       '--iterations', str(args.iterations), '--k', str(args.k),
                       '--timeout', str(args.timeout), '--output', str(folder), '--no-memory']
            command += ['--critic-iterations', str(getattr(args, 'critic_iterations', 5)),
                        '--critic-target', str(getattr(args, 'critic_target', 9.0)),
                        '--min-posts', str(getattr(args, 'min_posts', 5)),
                        '--target-posts', str(getattr(args, 'target_posts', 8)),
                        '--max-posts', str(getattr(args, 'max_posts', 10))]
            print(f'Generating {paper}, attempt {attempt}/3 (no human review or human revision)...', flush=True)
            try:
                with (folder / 'console.log').open('w', encoding='utf-8') as log:
                    result = subprocess.run(command, cwd=BASE, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=args.trial_timeout, check=False)
                if result.returncode:
                    detail = ''
                    metadata_path = folder / 'run.json'
                    if metadata_path.exists():
                        try:
                            detail = json.loads(metadata_path.read_text(encoding='utf-8')).get('error', '')
                        except (ValueError, OSError):
                            pass
                    entry['generation_error'] = (f'Generation exited with code {result.returncode}: '
                                                 f'{detail or "see console.log for details"}')
            except (subprocess.TimeoutExpired, OSError) as error:
                entry['generation_error'] = f'Generation failed: {error}'
            selections[paper].append(entry)
    return selections


def save_report(report, output):
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# AXA semantic similarity evaluation', '',
             f"Cosine threshold: **{report['threshold']}** (score >= threshold passes).", '',
             '| Paper | Similarities for attempts 1 / 2 / 3 | Pass@3 | Pass^3 |',
             '|---|---|---:|---:|']
    for paper in report['papers']:
        scores = ' / '.join(f"{trial['similarity']:.4f}" if trial['similarity'] is not None else 'ERROR'
                            for trial in paper['trials'])
        lines.append(f"| {paper['paper']} | {scores} | {paper['pass@3']} | {paper['pass^3']} |")
    lines += ['', f"Macro pass@3: **{report['macro_pass@3']:.3f}**; macro pass^3: **{report['macro_pass^3']:.3f}**.", '',
              'For each paper, pass@3 = any of its three trials passes; pass^3 = all three pass. '
              'Macro values average these binary outcomes over the three papers. Missing, duplicate, '
              'revised, failed, or unscorable trials count as failures. These are observed results from '
              'three runs, not confidence estimates.', '',
              'Semantic similarity does not verify factual accuracy, numerical agreement, evidence '
              'support, or complete key-point coverage. The default references are assistant-written '
              'single posts, not verified author ground truth. The default 0.80 threshold is a starting '
              'value, not a calibrated grading cutoff; set it before inspecting results.', '',
              'Post selection is 1-based and fixed before scoring, rather than choosing the most similar '
              'post. Independent trial folders cannot guarantee independent model randomness. The '
              'current generator uses temperature 0, so repeated outputs may be identical.', '',
              'See evaluation.json for selected texts, reference hashes, model settings, provenance, '
              'errors, and elapsed times. Embedding token usage is not exposed by this adapter; cost '
              'is not estimated. The default endpoint is local Ollama.', '']
    for paper in report['papers']:
        for trial in paper['trials']:
            if trial.get('error'):
                lines.append(f"- {paper['paper']}, attempt {trial['attempt']}: {trial['error']}")
    text = '\n'.join(lines)
    (output / 'evaluation.md').write_text(text, encoding='utf-8')
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['generate', 'existing'])
    parser.add_argument('--results-json', type=Path, help='Optional selection manifest instead of folder prompts.')
    parser.add_argument('--reference-dir', type=Path, default=BASE / 'documents' / 'codex_tweets')
    parser.add_argument('--threshold', type=float, default=0.80)
    parser.add_argument('--post-index', type=int, default=1, help='1-based output post to score; default 1.')
    parser.add_argument('--endpoint', default='http://localhost:11434/v1')
    parser.add_argument('--embedding-model', default='axa-embed-cpu')
    parser.add_argument('--model', default='axa-local')
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--critic-iterations', type=int, default=5)
    parser.add_argument('--critic-target', type=float, default=9.0)
    parser.add_argument('--min-posts', type=int, default=5)
    parser.add_argument('--target-posts', type=int, default=8)
    parser.add_argument('--max-posts', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--trial-timeout', type=float, default=1800, help='Wall-clock cap per generated trial in seconds.')
    parser.add_argument('--output', type=Path, default=BASE / 'evaluation_results' / datetime.now().strftime('semantic_%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not -1 <= args.threshold <= 1:
        parser.error('--threshold must be between -1 and 1.')
    if args.post_index < 1 or not 1 <= args.iterations <= 20 or not 1 <= args.k <= 20:
        parser.error('Require post-index >= 1, iterations 1..20, and k 1..20.')
    if not 0 <= args.critic_iterations <= 20 or not math.isfinite(args.critic_target) or not 1 <= args.critic_target <= 10:
        parser.error('Require critic-iterations 0..20 and a finite critic-target between 1 and 10.')
    if not 1 <= args.min_posts <= args.target_posts <= args.max_posts <= 10:
        parser.error('Require 1 <= min-posts <= target-posts <= max-posts <= 10.')
    if any(not math.isfinite(value) or value <= 0 for value in (args.timeout, args.trial_timeout)):
        parser.error('Timeouts must be finite and positive.')
    mode = args.mode or ('existing' if args.results_json else None)
    if mode is None:
        choice = input('Generate 3 runs per paper [G] or evaluate existing folders [E]? ').strip().lower()
        if choice not in ('g', 'e'):
            parser.error('Choose G or E.')
        mode = 'generate' if choice == 'g' else 'existing'
    if mode == 'generate' and args.results_json:
        parser.error('--results-json applies only to existing mode.')
    references = {paper: (args.reference_dir / filename).read_text(encoding='utf-8').strip()
                  for paper, (_, filename) in PAPERS.items()}
    if any(not text for text in references.values()):
        parser.error('Reference posts must be nonempty.')
    try:
        preflight_server(args.endpoint, args.embedding_model,
                         args.model if mode == 'generate' else None, min(args.timeout, 10))
    except ValueError as error:
        parser.error(str(error))
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Choose a new/empty output directory; existing reports will not be overwritten.')
    selections = None
    if mode == 'existing':
        selections = read_selections(args.results_json, args.post_index) if args.results_json else prompt_selections(args.post_index)
    output.mkdir(parents=True, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=args.embedding_model, base_url=args.endpoint, api_key='ollama',
                                  check_embedding_ctx_length=False, chunk_size=16,
                                  request_timeout=args.timeout, max_retries=0)
    started = time.perf_counter()
    if mode == 'generate':
        selections = generate_trials(args, output)
    report = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'mode': mode,
              'threshold': args.threshold, 'embedding_model': args.embedding_model,
              'endpoint': args.endpoint, 'reference_dir': str(args.reference_dir.resolve()),
              'reference_kind': 'user-selected reference posts; defaults to Codex baseline posts',
              'metric': 'cosine similarity >= threshold', 'attempts_per_paper': ATTEMPTS,
              'generation_settings': {'model': args.model, 'iterations': args.iterations, 'k': args.k,
                                      'timeout_seconds': args.timeout, 'trial_timeout_seconds': args.trial_timeout,
                                      'temperature': 0, 'review': False} if mode == 'generate' else None,
              'papers': []}
    if mode == 'generate':
        report['generation_settings'].update(
            max_critic_iterations=args.critic_iterations, critic_target_score=args.critic_target,
            thread_length={'minimum': args.min_posts, 'target': args.target_posts, 'maximum': args.max_posts})
    for paper in PAPERS:
        print(f'Scoring {paper}...', flush=True)
        scored = evaluate_paper(paper, references[paper], selections[paper], embeddings, args.threshold)
        scored['reference_file'] = str((args.reference_dir / PAPERS[paper][1]).resolve())
        report['papers'].append(scored)
    report['macro_pass@3'] = sum(paper['pass@3'] for paper in report['papers']) / len(PAPERS)
    report['macro_pass^3'] = sum(paper['pass^3'] for paper in report['papers']) / len(PAPERS)
    report['elapsed_seconds'] = time.perf_counter() - started
    save_report(report, output)


if __name__ == '__main__':
    main()
