"""Isolated graph worker. Import AXA only after selecting the requested snapshot."""
import argparse
import asyncio
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    output = args.config.parent
    root = Path(config['code_root']).resolve()
    # Remove the current source tree before loading any application modules.
    current = Path(__file__).resolve().parent
    sys.path[:] = [str(root)] + [p for p in sys.path if p and Path(p).resolve() != current]
    os.chdir(root)
    os.environ.update(OPENAI_API_KEY='ollama', OPENAI_BASE_URL=config['endpoint'],
                      OPENAI_API_BASE=config['endpoint'],
                      OPENAI_EMBEDDING_MODEL=config['embedding_model'])
    started = time.perf_counter()
    record = {'status': 'error', 'config': config}
    class ValidationLog(logging.Handler):
        def emit(self, entry):
            details = getattr(entry, 'validation_details', None)
            if details is not None:
                with (output / 'validation_errors.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'message': entry.getMessage(), **details},
                                            ensure_ascii=False, default=str) + '\n')
    validation_log = ValidationLog()
    logging.getLogger('AXA.validation').addHandler(validation_log)
    try:
        axa = importlib.import_module('AXA')
        if Path(axa.__file__).resolve().parent != root:
            raise RuntimeError('AXA import did not come from selected code snapshot')
        from langchain_openai import ChatOpenAI
        from langchain_core.callbacks import BaseCallbackHandler

        class Trace(BaseCallbackHandler):
            def write(self, entry):
                with (output / 'model_calls.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')

            def on_llm_end(self, response, **kwargs):
                usages = [getattr(getattr(g, 'message', None), 'usage_metadata', None)
                          for batch in response.generations for g in batch]
                with (output / 'usage.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'usage': usages}, default=str) + '\n')
                self.write({'event': 'model_end', 'run_id': str(kwargs.get('run_id')),
                            'outputs': [{'text': g.text,
                                         'message': getattr(g, 'message', None).model_dump()
                                         if getattr(g, 'message', None) is not None else None}
                                        for batch in response.generations for g in batch],
                            'usage': usages})

            def on_llm_error(self, error, **kwargs):
                self.write({'event': 'model_error', 'error': repr(error),
                            'run_id': str(kwargs.get('run_id'))})

            def on_chain_error(self, error, **kwargs):
                self.write({'event': 'chain_error', 'error': repr(error),
                            'run_id': str(kwargs.get('run_id')),
                            'correction': getattr(error, 'correction', None),
                            'rejected_output': getattr(error, 'llm_output', None)})

        trace = Trace()
        model = ChatOpenAI(model=config['model'], base_url=config['endpoint'], api_key='ollama',
                           temperature=0, timeout=config['request_timeout'], max_retries=0,
                           callbacks=[trace])
        state = {'fps': [Path(p) for p in config['sources']], 'chunks': [], 'retrieved_chunks': [],
                 'chunk_size': 1000, 'overlap': 200,
                 'startidx': {'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
                 'task_prompt': axa.DEFAULT_THREAD_TASK, 'current_thread': '',
                 'max_iterations': config['iterations'], 'max_revisions': 0}
        options = dict(llm=model, mode='hybrid', k=config['retrieval_k'], review=False,
                       callbacks=[trace])
        if config['system'] != 'v1':
            if config['system'] == 'axa_final':
                options['critic_llm'] = ChatOpenAI(
                    model=config['model'], base_url=config['endpoint'], api_key='ollama',
                    temperature=0, timeout=config.get('critic_timeout', 1200),
                    max_retries=0, callbacks=[trace])
            state.update(min_posts=5, target_posts=8, max_posts=10,
                         manual_review=config.get('manual_review', False),
                         max_critic_iterations=config.get('critic_iterations', 5),
                         critic_target_score=config.get('critic_target', 9.0))
            options.update(critic_enabled=config['system'] == 'axa_final', memory_enabled=False,
                           checkpoint_path=output / 'checkpoint.sqlite')
        # Do not adapt the old graph to new interfaces/behavior.
        inspect.signature(axa.run_axa).bind(state, **options)
        result = asyncio.run(axa.run_axa(state, **options))
        (output / 'state.json').write_text(json.dumps(result, indent=2, default=str,
                                                      ensure_ascii=False), encoding='utf-8')
        ok = bool(result.get('complete') and result.get('thread_posts'))
        failed = any(result.get(name) for name in ('revision_error', 'regeneration_error', 'critic_error'))
        if config['system'] == 'axa_final' and result.get('critic_status') == 'error':
            failed = True
        manual = config.get('manual_review', False)
        record.update(status='finished' if ok and (not failed or manual) else 'generation_failed',
                      artifact_status='complete_draft_available' if ok else 'incomplete_or_missing',
                      pipeline_success=ok and not failed,
                      complete=result.get('complete'), stop_reason=result.get('stop_reason'),
                      critic_status=result.get('critic_status'),
                      critic_loop_status=result.get('critic_loop_status'),
                      revision_error=result.get('revision_error'),
                      regeneration_error=result.get('regeneration_error'),
                      critic_error=result.get('critic_error'))
        if manual:
            record.update(manual_review_required=bool(ok), quality_approved=False,
                          scoring_protocol='manual-review-one-pass-v1')
            critique = result.get('critic_review') or {}
            lines = ['# Draft awaiting manual revision', '',
                     'Provisional score-only run. Independent factual verification was deferred. '
                     'Science criteria remain capped at 5; this is not a quality approval.', '',
                     f'In-loop critic mean: {critique.get("average_score", "unavailable")}. '
                     'The independent comparison score is recorded separately in score.json.', '',
                     '## Issues', '', *['- ' + issue for issue in critique.get('critical_issues', [])], '',
                     '## Suggested revisions', '',
                     *['- ' + issue for issue in critique.get('suggested_revisions', [])], '',
                     '## Draft', '', result.get('current_thread', '')]
            if result.get('critic_error'):
                lines[6:6] = ['Critic error: ' + result['critic_error'], '']
            (output / 'manual_review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {error}'
        chain, seen, cause = [], set(), error
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            detail = {'type': type(cause).__name__, 'message': str(cause),
                      'correction': getattr(cause, 'correction', None),
                      'rejected_output': getattr(cause, 'llm_output', None)}
            if hasattr(cause, 'errors') and callable(cause.errors):
                detail['validation_errors'] = cause.errors()
            chain.append(detail)
            cause = cause.__cause__ or cause.__context__
        details = {'exceptions': chain, 'traceback': traceback.format_exc()}
        (output / 'error.json').write_text(json.dumps(details, ensure_ascii=False, indent=2,
                                                     default=str), encoding='utf-8')
        record['error_details'] = 'error.json'
    finally:
        logging.getLogger('AXA.validation').removeHandler(validation_log)
        record['elapsed_seconds'] = time.perf_counter() - started
        (output / 'generation.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return 0 if record['status'] == 'finished' else 1


if __name__ == '__main__':
    raise SystemExit(main())
