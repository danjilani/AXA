import asyncio
import json
from pathlib import Path
import subprocess

import pytest

import AXA_compare as comparison
from utils.comparison_utils import (CRITERIA, ThreadScore, compare_attempt, critic_rubric,
                                    evidence_packet, grade_thread, observed_metrics,
                                    read_posts, score_average, summarize_scores, scoring_schema)


def score(n=7):
    return {**{name: {'score': n, 'reason': 'Supported assessment', 'chunk_ids': ['P1']}
               for name in CRITERIA}, 'evidence_limitations': 'Only supplied evidence assessed.'}


def synthetic_audit(messages):
    data = json.loads(messages[1].content)
    if 'source_sentences' not in data:
        return None
    return {'posts': [{'post_number': p['post_number'], 'claims': [],
                       'no_factual_claims_reason': 'Synthetic nonfactual test text.'}
                      for p in data['posts']]}


@pytest.mark.parametrize('candidate,reference,win', [(8, 7, True), (7, 7, True), (6, 7, False)])
def test_reference_comparison_includes_ties(candidate, reference, win):
    result = compare_attempt(score(candidate), score(reference))
    assert result['win'] is win
    assert result['delta'] == candidate - reference


def test_ties_pass_any_and_all_metrics():
    tied = compare_attempt(score(7), score(7))
    metrics = observed_metrics([tied] * 3, 3)
    assert metrics['pass@3'] is True and metrics['pass^3'] is True
    assert metrics['wins'] == 3
    failed = compare_attempt(None, score(7), False)
    metrics = observed_metrics([tied, failed, tied], 3)
    assert metrics['pass@3'] is True and metrics['pass^3'] is False


def test_report_recalculates_historical_ties_without_model_calls(tmp_path):
    args = comparison.build_parser().parse_args([
        'report', '--output', str(tmp_path), '--systems', 'axa_final'])
    plan = {'identity': 'saved-plan', 'config': {
        'cases': [{'id': 'case'}], 'systems': ['axa_final'], 'k': 3,
        'judge_model': args.judge_model, 'evidence_characters': args.evidence_characters}}
    comparison.write_json(tmp_path / 'case/reference_score.json', {'status': 'scored', 'score': score(7)})
    rows = []
    for attempt in range(1, 4):
        comparison.write_json(tmp_path / f'case/axa_final/{attempt}/score.json',
                              {'status': 'scored', 'score': score(7)})
        rows.append({'case': 'case', 'system': 'axa_final', 'attempt': attempt,
                     'candidate_average': 7, 'reference_average': 7,
                     'status': 'scored', 'win': False, 'delta': 0})
    comparison.write_json(tmp_path / 'plan.json', plan)
    comparison.write_json(tmp_path / 'summary.json', {'plan_identity': plan['identity'], 'attempts': rows})
    comparison.main(['report', '--output', str(tmp_path)])
    summary = comparison.read_json(tmp_path / 'summary.json')
    assert summary['systems']['axa_final']['pass@3'] == 1
    assert summary['systems']['axa_final']['pass^3'] == 1
    assert all(row['win'] is True for row in summary['attempts'])
    assert comparison.read_json(tmp_path / 'case/axa_final/1/comparison.json')['win'] is True
    assert 'Ties pass.' in (tmp_path / 'summary.md').read_text(encoding='utf-8')


def test_failure_and_unscorable_are_distinct():
    assert compare_attempt(None, score(), False)['win'] is False
    assert compare_attempt(None, score(), True)['win'] is None
    assert compare_attempt(score(), None)['win'] is None
    attempts = [compare_attempt(score(9), score()), compare_attempt(None, score(), False),
                compare_attempt(score(8), score())]
    metrics = observed_metrics(attempts, 3)
    assert metrics['pass@3'] is True and metrics['pass^3'] is False
    assert metrics['wins'] == 2
    assert observed_metrics(attempts[:2], 3)['eligible'] is False
    attempts[1] = compare_attempt(None, score())
    assert observed_metrics(attempts, 3)['pass@3'] is None


def test_uses_actual_critic_rubric_and_strict_scores():
    rubric = critic_rubric()
    assert all(name in rubric for name in CRITERIA)
    assert '1-2 unacceptable/major failures' in rubric
    assert score_average(score(8)) == 8
    invalid = score()
    invalid['clarity']['score'] = 7.5
    with pytest.raises(ValueError):
        ThreadScore.model_validate(invalid)


def test_evidence_selection_is_shared_and_auditable():
    paper = ''.join(str(i % 10) for i in range(100000))
    packet = evidence_packet(paper, 32000)
    assert packet == evidence_packet(paper, 32000)
    assert len(packet['passages']) == 16
    assert sum(len(p['chunk_text']) for p in packet['passages']) == 32000
    assert packet['passages'][-1]['offset'] + len(packet['passages'][-1]['chunk_text']) == len(paper)
    assert evidence_packet(paper, 0)['passages'][0]['chunk_text'] == paper
    with pytest.raises(ValueError):
        evidence_packet(paper, 1)


@pytest.mark.parametrize('key', ['posts', 'thread_posts', None])
def test_references_are_not_truncated_to_ten_posts(tmp_path, key):
    posts = [{'text': f'Complete post {i}.'} for i in range(23)]
    target = tmp_path / 'thread.json'
    target.write_text(json.dumps({key: posts} if key else posts), encoding='utf-8')
    assert len(read_posts(target)) == 23


def test_judge_blind_whole_thread_with_shared_evidence():
    captured = []

    class Judge:
        def with_structured_output(self, schema, **kwargs):
            return self

        async def ainvoke(self, messages):
            if (audit := synthetic_audit(messages)) is not None:
                return audit
            captured.extend(messages)
            return score()

    posts = [{'text': 'A complete post.'} for i in range(16)]
    packet = evidence_packet('A complete paper.')
    result = asyncio.run(grade_thread(posts, packet, Judge()))
    payload = json.loads(captured[1].content)
    assert payload['posts'] == posts and payload['evidence'] == packet
    assert 'claim_verification' in payload
    assert 'reference' not in payload and 'system' not in payload
    assert score_average(result) == 7


def test_judge_cannot_invent_source_ids():
    class Judge:
        def with_structured_output(self, *args, **kwargs):
            return self

        async def ainvoke(self, messages):
            if (audit := synthetic_audit(messages)) is not None:
                return audit
            response = score()
            response['clarity']['chunk_ids'] = ['invented']
            return response

    with pytest.raises(ValueError, match='outside'):
        asyncio.run(grade_thread([{'text': 'A post.'}], evidence_packet('Paper.'), Judge()))


def test_grading_schema_and_retry_both_restrict_evidence_ids():
    schema = scoring_schema({'P2', 'P9'}).model_json_schema()
    assert schema['$defs']['CriterionScore']['properties']['chunk_ids']['items']['enum'] == ['P2', 'P9']
    calls = []
    class Judge:
        def with_structured_output(self, *args, **kwargs):
            return self

        async def ainvoke(self, messages):
            if (audit := synthetic_audit(messages)) is not None:
                return audit
            data = json.loads(messages[1].content)
            calls.append(data)
            result = score()
            if len(calls) == 1:
                result['clarity']['chunk_ids'] = ['M999']
            else:
                assert data['validation_correction']['allowed_chunk_ids'] == ['P1']
                assert 'outside' in data['validation_correction']['error']
                assert data['validation_correction']['previous_output']['clarity']['chunk_ids'] == ['M999']
            return result
    result = asyncio.run(grade_thread([{'text': 'A post.'}], evidence_packet('Paper.'), Judge()))
    assert len(calls) == 2 and score_average(result) == 7


def test_codex_requires_length_and_numbering_budget():
    result = comparison.validate_codex_posts({'posts': [{'text': 'A complete post.'}] * 8})
    assert result[2]['text'].startswith('[3/8] ')
    with pytest.raises(ValueError, match='5–10'):
        comparison.validate_codex_posts({'posts': [{'text': 'Short.'}] * 2})
    with pytest.raises(ValueError, match='280'):
        comparison.validate_codex_posts({'posts': [{'text': 'x' * 280}] * 8})


def test_frozen_v1_matches_git_and_excludes_current_critic(tmp_path):
    root, sha = comparison.snapshot_v1(tmp_path / 'snapshot')
    expected = subprocess.check_output(['git', 'show', f'{sha}:files/AXA.py'], cwd=comparison.REPO)
    # git archive honors checkout/export line endings on this Windows repo.
    assert (root / 'AXA.py').read_bytes().replace(b'\r\n', b'\n') == expected.replace(b'\r\n', b'\n')
    assert 'critic_enabled' not in (root / 'AXA.py').read_text(encoding='utf-8')
    assert not (root / 'utils/critic_utils.py').exists()
    assert not list(root.rglob('*.pyc'))


def test_score_cache_invalidates_changed_thread(tmp_path):
    class Judge:
        calls = 0

        def with_structured_output(self, *args, **kwargs):
            return self

        async def ainvoke(self, messages):
            if (audit := synthetic_audit(messages)) is not None:
                return audit
            self.calls += 1
            return score()

    async def check():
        model = Judge()
        target = tmp_path / 'score.json'
        evidence = evidence_packet('Paper.')
        for text in ('First.', 'First.', 'Changed.'):
            await comparison.cached_grade(target, [{'text': text}], evidence, model, 'config')
        assert model.calls == 2

    asyncio.run(check())


def test_score_pipeline_counts_generation_failure_without_judging_it(tmp_path, monkeypatch):
    class Judge:
        calls = 0

        def __init__(self, **kwargs):
            assert kwargs['timeout'] == 1200

        def with_structured_output(self, *args, **kwargs):
            return self

        async def ainvoke(self, messages):
            if (audit := synthetic_audit(messages)) is not None:
                return audit
            Judge.calls += 1
            return score(7 if Judge.calls == 1 else 8)

    import langchain_openai
    monkeypatch.setattr(langchain_openai, 'ChatOpenAI', Judge)
    paper = tmp_path / 'paper.txt'
    paper.write_text('Methods and results.', encoding='utf-8')
    reference = tmp_path / 'tweets.json'
    comparison.write_json(reference, {'posts': [{'text': 'Reference.'}] * 16})
    for attempt, status in ((1, 'finished'), (2, 'generation_failed'), (3, 'finished')):
        folder = tmp_path / 'case/axa_no_critic' / str(attempt)
        comparison.write_json(folder / 'generation.json', {'status': status})
        if status == 'finished':
            comparison.write_json(folder / 'state.json', {'thread_posts': [{'text': 'Post.'}] * 8})
    args = comparison.build_parser().parse_args(['score', '--output', str(tmp_path),
                                                '--systems', 'axa_no_critic'])
    plan = {'identity': 'test', 'config': {'cases': [{'id': 'case', 'sources': [str(paper)],
                                                    'reference': str(reference)}]}}
    asyncio.run(comparison.evaluate(args, plan))
    summary = comparison.read_json(tmp_path / 'summary.json')
    aggregate = summary['systems']['axa_no_critic']
    assert aggregate['pass@3'] == 1 and aggregate['pass^3'] == 0
    assert summary['attempts'][1]['win'] is False
    assert Judge.calls == 3
    assert summary['reference']['average_score'] == 7
    assert summary['reference']['scored_threads'] == 1  # Not repeated per architecture/attempt.
    assert aggregate['average_score'] == 8
    assert aggregate['scored_threads'] == 2  # Failed generation is not a score of zero.
    assert aggregate['criterion_averages']['engagement'] == 8
    assert aggregate['case_scores']['case']['average_score'] == 8
    markdown = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert '| reference (GT) | 7.00 |' in markdown
    assert '| case | 7.00 | 8.00 |' in markdown

    plan['config'].update(systems=args.systems, k=args.k, judge_model=args.judge_model,
                          evidence_characters=args.evidence_characters)
    comparison.write_json(tmp_path / 'plan.json', plan)
    comparison.main(['report', '--output', str(tmp_path)])
    assert Judge.calls == 3  # Refreshing old results performs no new judging/generation.
    assert comparison.read_json(tmp_path / 'summary.json') == summary


def test_score_averages_weight_papers_equally_and_preserve_missing_counts():
    result = summarize_scores({'paper1': [score(10)] * 3, 'paper2': [score(2)], 'paper3': []})
    assert result['average_score'] == 6
    assert result['criterion_averages']['clarity'] == 6
    assert result['scored_threads'] == 4
    assert result['scored_cases'] == 2 and result['total_cases'] == 3
    assert result['case_scores']['paper3']['average_score'] is None
    assert summarize_scores({'missing': []})['average_score'] is None


def test_retained_complete_draft_is_scored_separately_without_changing_failure(tmp_path, monkeypatch):
    paper = tmp_path / 'paper.txt'
    paper.write_text('Methods and results.', encoding='utf-8')
    reference = tmp_path / 'reference.json'
    comparison.write_json(reference, {'posts': [{'text': 'Human reference.'}]})
    folder = tmp_path / 'case/axa_final/1'
    comparison.write_json(folder / 'generation.json', {'status': 'generation_failed', 'complete': True,
                                                      'critic_loop_status': 'revision_error'})
    comparison.write_json(folder / 'state.json', {'thread_posts': [{'text': 'Complete post.'}] * 8})
    async def grader(path, *args):
        rating = score(7 if path.name == 'reference_score.json' else 8)
        comparison.write_json(path, {'status': 'scored', 'score': rating})
        return rating
    monkeypatch.setattr(comparison, 'cached_grade', grader)
    args = comparison.build_parser().parse_args(['score', '--output', str(tmp_path), '--systems',
                                                'axa_final', '--attempts', '1', '--k', '1'])
    plan = {'identity': 'test', 'config': {'cases': [{'id': 'case', 'sources': [str(paper)],
                                                    'reference': str(reference)}]}}
    asyncio.run(comparison.evaluate(args, plan))
    summary = comparison.read_json(tmp_path / 'summary.json')
    result = summary['systems']['axa_final']
    assert result['average_score'] is None and result['pass@1'] == 0
    assert result['available_drafts']['average_score'] == 8
    assert summary['attempts'][0]['win'] is False
    assert summary['attempts'][0]['artifact_status'] == 'retained_after_pipeline_error'
    assert comparison.read_json(folder / 'generation.json')['status'] == 'generation_failed'


def test_codex_generation_requires_explicit_model_before_any_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, 'prepare', lambda _: {'config': {'cases': []}, 'generated_trials': 0})
    with pytest.raises(ValueError, match='--codex-model'):
        comparison.main(['generate', '--output', str(tmp_path), '--systems', 'codex_fullpaper',
                         '--codex-baseline-mode', 'cli'])


@pytest.mark.parametrize('system,critic_enabled', [('axa_final', True), ('axa_no_critic', False), ('v1', None)])
def test_worker_isolates_imports_and_disables_review_and_memory(tmp_path, system, critic_enabled):
    root = tmp_path / 'isolated_code'
    root.mkdir()
    (root / 'AXA.py').write_text('''
DEFAULT_THREAD_TASK = 'Explain paper.'
async def run_axa(state, **kwargs):
    assert kwargs['review'] is False
    assert kwargs['llm'].request_timeout == 1
    if kwargs.get('critic_enabled'):
        assert kwargs['critic_llm'].request_timeout == 17
        assert kwargs['critic_llm'].root_async_client.timeout == 17
    else:
        assert 'critic_llm' not in kwargs
    if 'critic_enabled' in kwargs:
        assert kwargs['memory_enabled'] is False
        assert state['max_critic_iterations'] == 1
        assert state['critic_target_score'] == 8.5
    return {'complete': True, 'thread_posts': [{'text': 'Complete post.'}],
            'selected_critic': kwargs.get('critic_enabled'), 'stop_reason': 'complete',
            'sources': [str(p) for p in state['fps']]}
''', encoding='utf-8')
    config = {'code_root': str(root), 'endpoint': 'http://localhost:11434/v1',
              'embedding_model': 'unused', 'model': 'unused', 'request_timeout': 1,
              'sources': [str(tmp_path / 'paper.txt')], 'iterations': 3,
              'retrieval_k': 5, 'system': system, 'critic_iterations': 1, 'critic_target': 8.5,
              'critic_timeout': 17}
    comparison.write_json(tmp_path / 'worker.json', config)
    process = subprocess.run([comparison.sys.executable, '-B', str(comparison.BASE / 'comparison_worker.py'),
                              str(tmp_path / 'worker.json')], capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stderr
    state = comparison.read_json(tmp_path / 'state.json')
    assert state['selected_critic'] is critic_enabled
    assert state['sources'] == config['sources']


def test_codex_backend_supplies_entire_paper_and_records_real_usage(tmp_path, monkeypatch):
    paper = tmp_path / 'paper.txt'
    source = 'START ' + 'Full scientific source. ' * 6000 + ' END'
    paper.write_text(source, encoding='utf-8')
    output = tmp_path / 'trial'
    output.mkdir()
    args = comparison.build_parser().parse_args(['generate', '--output', str(tmp_path),
                                                '--codex-model', 'explicit-codex-model'])
    monkeypatch.setattr(comparison.shutil, 'which', lambda name: 'codex.exe')
    monkeypatch.setattr(comparison.subprocess, 'check_output', lambda *a, **k: 'codex test-version')

    def fake_process(command, **kwargs):
        assert source in kwargs['input']
        assert '--ignore-user-config' in command
        assert '--ephemeral' in command
        assert 'explicit-codex-model' in command
        assert command[-1] == '-'
        comparison.write_json(output / 'response.json', {'posts': [{'text': 'Complete post.'}] * 8})
        kwargs['stdout'].write(json.dumps({'type': 'turn.completed',
                                          'usage': {'input_tokens': 123, 'output_tokens': 45}}) + '\n')
        return 0

    monkeypatch.setattr(comparison, 'bounded_process', fake_process)
    comparison.generate_codex(args, {'id': 'case', 'sources': [str(paper)],
                                     'paper_characters': len(source)}, output)
    metadata = comparison.read_json(output / 'generation.json')
    assert metadata['status'] == 'finished'
    assert metadata['usage'] == [{'input_tokens': 123, 'output_tokens': 45}]
    assert '123' in (output / 'generation.md').read_text(encoding='utf-8')
    assert len(comparison.read_json(output / 'state.json')['thread_posts']) == 8


def test_clinical_manifest_and_aliases():
    from utils.document_utils import get_fps
    cases = comparison.read_json(comparison.BASE / 'evaluation_cases.json')
    assert {case['id'] for case in cases} == {'peptic', 'vitamins', 'andromeda', 'preoxi', 'prevent', 'challenge'}
    assert next(case for case in cases if case['id'] == 'peptic')['evaluation_role'] == 'development'
    for case in cases:
        assert get_fps(case['id'])[0].parent.parent.name == case['directory']
        assert all('tweets' not in path.parts for path in get_fps(case['id']))


def test_development_case_warning_is_in_the_comparison_report(tmp_path):
    args = comparison.build_parser().parse_args(['report', '--output', str(tmp_path),
        '--systems', 'axa_final', '--attempts', '1', '--k', '1', '--manual-review'])
    plan = {'identity': 'test', 'config': {'cases': [{'id': 'peptic', 'evaluation_role': 'development'}],
                                        'manual_review': True}}
    rows = [{'case': 'peptic', 'system': 'axa_final', 'attempt': 1, 'candidate_average': None,
             'available_draft_average': None, 'reference_average': None,
             'status': 'not_run', 'win': None, 'delta': None}]
    comparison.write_summary(args, plan, rows)
    report = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert 'Development-case inclusion:' in report and 'peptic' in report
    assert 'must not be described as untouched held-out performance' in report
    assert 'Provisional manual-review protocol' in report
    assert not report.startswith('# AXA held-out')


def test_draft_error_keeps_field_and_rejected_nonstring_input(caplog):
    import AXA
    from pydantic import BaseModel, Field, ValidationError

    class Payload(BaseModel):
        posts: list[str] = Field(min_length=5)

    try:
        Payload(posts=['Rejected short draft.'])
    except ValidationError as failure:
        with caplog.at_level('WARNING', logger='AXA.validation'):
            error = AXA.draft_output_error(failure, {'posts': ['Rejected short draft.']})
    assert 'posts:' in str(error)
    assert error.correction['previous_output']['posts'] == ['Rejected short draft.']
    assert error.correction['issues'][0]['rejected_input'] == ['Rejected short draft.']
    event = next(r for r in caplog.records if r.name == 'AXA.validation')
    assert event.validation_details == error.correction


def test_failed_worker_retains_raw_output_validation_and_exception_chain(tmp_path):
    root = tmp_path / 'isolated_code'
    root.mkdir()
    (root / 'AXA.py').write_text('''
import logging
from langchain_core.outputs import LLMResult, ChatGeneration
from langchain_core.messages import AIMessage
DEFAULT_THREAD_TASK = 'Explain paper.'
class DraftValidationError(ValueError):
    def __init__(self):
        super().__init__('posts.0.chunk_ids: Unavailable source M999')
        self.correction = {'issues': [{'field': 'posts.0.chunk_ids', 'problem': 'Unavailable source M999'}],
                           'previous_output': {'posts': [{'text': 'Rejected draft.', 'chunk_ids': ['M999']}]}}
async def run_axa(state, **kwargs):
    response = LLMResult(generations=[[ChatGeneration(message=AIMessage(content='{"posts": "raw rejected JSON"}'))]])
    for callback in kwargs['callbacks']:
        callback.on_llm_end(response)
    error = DraftValidationError()
    logging.getLogger('AXA.validation').warning(str(error), extra={'validation_details': error.correction})
    try:
        raise ValueError('Underlying schema parse failed')
    except ValueError as cause:
        raise error from cause
''', encoding='utf-8')
    config = {'code_root': str(root), 'endpoint': 'http://localhost:11434/v1',
              'embedding_model': 'unused', 'model': 'unused', 'request_timeout': 1,
              'sources': [], 'iterations': 3, 'retrieval_k': 5, 'system': 'axa_final'}
    comparison.write_json(tmp_path / 'worker.json', config)
    process = subprocess.run([comparison.sys.executable, '-B', str(comparison.BASE / 'comparison_worker.py'),
                              str(tmp_path / 'worker.json')], capture_output=True, text=True, timeout=30)
    assert process.returncode == 1, process.stderr
    metadata = comparison.read_json(tmp_path / 'generation.json')
    assert metadata['error_details'] == 'error.json'
    errors = comparison.read_json(tmp_path / 'error.json')
    assert errors['exceptions'][0]['correction']['previous_output']['posts'][0]['text'] == 'Rejected draft.'
    assert errors['exceptions'][1]['message'] == 'Underlying schema parse failed'
    assert 'Traceback' in errors['traceback']
    events = [json.loads(line) for line in (tmp_path / 'model_calls.jsonl').read_text(encoding='utf-8').splitlines()]
    assert 'raw rejected JSON' in events[0]['outputs'][0]['text']
    validation = json.loads((tmp_path / 'validation_errors.jsonl').read_text(encoding='utf-8'))
    assert validation['issues'][0]['field'] == 'posts.0.chunk_ids'
