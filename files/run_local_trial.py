"""Save an actual paper/Ollama hybrid-search trial and its model-call trace."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from AXA import run_axa, REGENERATE_BELOW_SCORE
from utils.document_utils import get_fps
from utils.query_utils import DEFAULT_THREAD_TASK
from utils.critic_utils import format_critique
from utils.thread_display import save_thread_artifacts, format_thread_preview
from utils.revision_utils import format_revision_verification


class TrialTrace(BaseCallbackHandler):
    def __init__(self, path):
        self.path = path
        self.started = {}

    def write(self, record):
        with self.path.open('a', encoding='utf-8') as output:
            output.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.started[run_id] = time.perf_counter()
        self.write({'event': 'model_start', 'run_id': str(run_id),
                    'messages': [[{'role': m.type, 'content': m.content} for m in batch]
                                 for batch in messages]})
        print('Calling local model...', flush=True)

    def on_llm_end(self, response, *, run_id, **kwargs):
        elapsed = time.perf_counter() - self.started.pop(run_id, time.perf_counter())
        generations = [generation for batch in response.generations for generation in batch]
        self.write({'event': 'model_end', 'run_id': str(run_id), 'elapsed_seconds': elapsed,
                    'outputs': [g.text for g in generations],
                    'usage': [getattr(getattr(g, 'message', None), 'usage_metadata', None)
                              for g in generations]})
        print(f'Local model returned after {elapsed:.1f}s.', flush=True)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.write({'event': 'model_error', 'run_id': str(run_id), 'error': str(error)})

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        self.started[run_id] = time.perf_counter()
        self.write({'event': 'tool_start', 'run_id': str(run_id),
                    'name': (serialized or {}).get('name'),
                    'arguments': inputs if inputs is not None else input_str})

    def on_tool_end(self, output, *, run_id, **kwargs):
        self.write({'event': 'tool_end', 'run_id': str(run_id), 'result': output,
                    'elapsed_seconds': time.perf_counter() - self.started.pop(run_id, time.perf_counter())})

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.write({'event': 'tool_error', 'run_id': str(run_id), 'error': str(error),
                    'elapsed_seconds': time.perf_counter() - self.started.pop(run_id, time.perf_counter())})


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--article', choices=['peptic', 'vitamins', 'andromeda', 'preoxi', 'prevent',
                                             'challenge', 'flash2', 'hydroclimate', 'mapgeometry'], default='peptic')
    parser.add_argument('--model', default='axa-local')
    parser.add_argument('--embedding-model', default='embeddinggemma')
    parser.add_argument('--endpoint', default='http://localhost:11434/v1')
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--review', action='store_true', help='Review and revise the draft interactively.')
    parser.add_argument('--no-memory', action='store_true', help='Do not load, infer, or save writing preferences.')
    parser.add_argument('--memory-path', type=Path, help='Use a separate local preference database.')
    parser.add_argument('--max-revisions', type=int, default=3)
    parser.add_argument('--critic-model', help='Optional separate local critic model; defaults to --model.')
    parser.add_argument('--critic-timeout', type=float, default=1200,
                        help='Seconds per in-loop critic/auditor request (default: 1200).')
    parser.add_argument('--no-critic', action='store_true')
    parser.add_argument('--critic-iterations', type=int, default=5)
    parser.add_argument('--critic-target', type=float, default=9.0)
    parser.add_argument('--min-posts', type=int, default=5)
    parser.add_argument('--target-posts', type=int, default=8)
    parser.add_argument('--max-posts', type=int, default=10)
    parser.add_argument('--output', type=Path, required=True)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if min(args.timeout, args.critic_timeout) <= 0:
        raise ValueError('Model and critic timeouts must be positive.')
    args.output.mkdir(parents=True, exist_ok=True)
    trace_path = args.output / 'model_calls.jsonl'
    if trace_path.exists():
        raise ValueError('Choose a new output directory rather than mixing trial traces.')
    # Explicit process-local settings prevent accidental hosted API use.
    os.environ['OPENAI_BASE_URL'] = args.endpoint
    os.environ['OPENAI_API_BASE'] = args.endpoint
    os.environ['OPENAI_API_KEY'] = 'ollama'
    os.environ['OPENAI_EMBEDDING_MODEL'] = args.embedding_model
    trace = TrialTrace(trace_path)
    model = ChatOpenAI(model=args.model, base_url=args.endpoint, api_key='ollama',
                       temperature=0, timeout=args.timeout, max_retries=0)
    critic_model = (ChatOpenAI(model=args.critic_model or args.model, base_url=args.endpoint, api_key='ollama',
                              temperature=0, timeout=args.critic_timeout, max_retries=0)
                    if not args.no_critic else None)
    state = dict(fps=get_fps(args.article), chunks=[], retrieved_chunks=[],
                 chunk_size=1000, overlap=200,
                 startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
                 task_prompt=DEFAULT_THREAD_TASK, current_thread='', max_iterations=args.iterations,
                 max_revisions=args.max_revisions,
                 max_critic_iterations=args.critic_iterations, critic_target_score=args.critic_target,
                 min_posts=args.min_posts, target_posts=args.target_posts, max_posts=args.max_posts)
    metadata = {'article': args.article, 'model': args.model, 'embedding_model': args.embedding_model,
                'endpoint': args.endpoint, 'retrieval': 'hybrid', 'k': args.k,
                'max_iterations': args.iterations, 'temperature': 0,
                'review': args.review, 'max_revisions': args.max_revisions,
                'memory_enabled': not args.no_memory,
                'critic_enabled': not args.no_critic, 'critic_model': args.critic_model or args.model,
                'request_timeout': args.timeout, 'critic_timeout': args.critic_timeout,
                'max_critic_iterations': args.critic_iterations, 'critic_target_score': args.critic_target,
                'regenerate_below_score': REGENERATE_BELOW_SCORE,
                'thread_length': {'minimum': args.min_posts, 'target': args.target_posts, 'maximum': args.max_posts},
                'input_files': [str(p) for p in state['fps']]}
    started = time.perf_counter()
    try:
        result = asyncio.run(run_axa(state, llm=model, mode='hybrid', k=args.k,
                                    review=args.review, callbacks=[trace], critic_llm=critic_model,
                                    critic_model_name=args.critic_model, critic_enabled=not args.no_critic,
                                    memory_enabled=not args.no_memory, memory_path=args.memory_path))
        save_thread_artifacts(result, args.output)
        (args.output / 'preference_memory.json').write_text(json.dumps({
            'status': result.get('preference_memory_status'), 'error': result.get('preference_memory_error'),
            'applied_preferences': result.get('writing_preferences', []) if not args.no_memory else [],
            'proposals': result.get('preference_proposals', []),
            'decisions': result.get('preference_decisions', [])}, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.output / 'revision_verification.json').write_text(json.dumps({
            'status': result.get('human_revision_status', 'not_run'),
            'plan': result.get('human_revision_plan'), 'verification': result.get('human_revision_verification'),
            'history': result.get('human_revision_history', []),
            'error': result.get('revision_error', '')}, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.output / 'critic.json').write_text(json.dumps({
            'status': result.get('critic_status'), 'error': result.get('critic_error'),
            'review': result.get('critic_review'), 'history': result.get('critic_history', []),
            'correction_rounds': result.get('critic_iteration'),
            'regeneration_count': result.get('regeneration_count'),
            'last_action': result.get('critic_action'),
            'critic_source_ids': result.get('critic_source_ids', []),
            'regeneration_error': result.get('regeneration_error'),
            'loop_status': result.get('critic_loop_status')}, ensure_ascii=False, indent=2), encoding='utf-8')
        metadata.update(status='finished', complete=result['complete'],
                        stop_reason=result['stop_reason'], iterations=result['iteration'],
                        revision_count=result['revision_count'], human_approved=result['human_approved'],
                        human_revision_status=result.get('human_revision_status', 'not_run'),
                        critic_status=result.get('critic_status'), critic_iteration=result.get('critic_iteration'),
                        critic_loop_status=result.get('critic_loop_status'),
                        regeneration_count=result.get('regeneration_count'), critic_action=result.get('critic_action'))
        print('\n' + format_critique(result), flush=True)
        if result.get('human_revision_status', 'not_run') != 'not_run':
            print(format_revision_verification(result), flush=True)
        print(format_thread_preview(result), flush=True)
    except Exception as error:
        metadata.update(status='error', error=str(error))
        raise
    finally:
        metadata['elapsed_seconds'] = time.perf_counter() - started
        (args.output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
