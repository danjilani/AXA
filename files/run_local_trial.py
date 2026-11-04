"""Save an actual PEPTIC/Ollama hybrid-search trial and its model-call trace."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from AXA import run_axa
from utils.document_utils import get_fps
from utils.query_utils import DEFAULT_THREAD_TASK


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='axa-local')
    parser.add_argument('--embedding-model', default='embeddinggemma')
    parser.add_argument('--endpoint', default='http://localhost:11434/v1')
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trace_path = args.output / 'model_calls.jsonl'
    if trace_path.exists():
        raise ValueError('Choose a new output directory rather than mixing trial traces.')
    # Explicit process-local settings prevent accidental hosted API use.
    os.environ['OPENAI_BASE_URL'] = args.endpoint
    os.environ['OPENAI_API_BASE'] = args.endpoint
    os.environ['OPENAI_API_KEY'] = 'ollama'
    os.environ['OPENAI_EMBEDDING_MODEL'] = args.embedding_model
    model = ChatOpenAI(model=args.model, base_url=args.endpoint, api_key='ollama',
                       temperature=0, timeout=args.timeout, max_retries=0,
                       callbacks=[TrialTrace(trace_path)])
    state = dict(fps=get_fps('peptic'), chunks=[], retrieved_chunks=[],
                 chunk_size=1000, overlap=200,
                 startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
                 task_prompt=DEFAULT_THREAD_TASK, current_thread='', max_iterations=args.iterations)
    metadata = {'model': args.model, 'embedding_model': args.embedding_model,
                'endpoint': args.endpoint, 'retrieval': 'hybrid', 'k': args.k,
                'max_iterations': args.iterations, 'temperature': 0,
                'input_files': [str(p) for p in state['fps']]}
    started = time.perf_counter()
    try:
        result = asyncio.run(run_axa(state, llm=model, mode='hybrid', k=args.k))
        (args.output / 'state.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        (args.output / 'thread.md').write_text(result['current_thread'] + '\n', encoding='utf-8')
        metadata.update(status='finished', complete=result['complete'],
                        stop_reason=result['stop_reason'], iterations=result['iteration'])
        print(result['current_thread'], flush=True)
    except Exception as error:
        metadata.update(status='error', error=str(error))
        raise
    finally:
        metadata['elapsed_seconds'] = time.perf_counter() - started
        (args.output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
