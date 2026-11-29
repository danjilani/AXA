"""Score unresolved drafts under an explicit, comparable provisional protocol."""
import asyncio
import json
import subprocess

from langchain_core.runnables import RunnableLambda

import AXA
import AXA_compare as comparison
from utils import comparison_utils, critic_utils
from utils.factuality_utils import manual_review_audit
from test_critic_loop import Writer, Critic, search


def test_deferral_is_not_reported_as_verified_or_confirmed_contradiction():
    audit = manual_review_audit([{'text': 'A claim.'}, {'text': 'Another claim.'}])
    assert audit['verification_deferred'] and audit['major_contradictions'] == 0
    assert len(audit['posts']) == 2 and audit['unsupported_claims'] == 3
    assert all(c['verdict'] == 'insufficient_evidence' and not c['source_quotes']
               for p in audit['posts'] for c in p['claims'])


def test_provisional_grading_skips_verification_and_returns_five_capped_scores(monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError('Manual mode must not run the slow independent audit')
    monkeypatch.setattr(comparison_utils, 'audit_thread', forbidden)
    calls = []
    class Judge:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                calls.append(json.loads(messages[1].content))
                return {**{key: {'score': 9, 'reason': 'Model rating.', 'chunk_ids': ['P1']}
                           for key in comparison_utils.CRITERIA},
                        'evidence_limitations': 'Manual verification is pending.'}
            return RunnableLambda(respond)
    result = asyncio.run(comparison_utils.grade_thread([{'text': 'Unresolved claim.'}],
        comparison_utils.evidence_packet('Paper text.'), Judge(), manual_review=True))
    assert len(calls) == 1
    assert result['results_relevance']['score'] == result['paper_methodology']['score'] == 5
    assert comparison_utils.score_average(result) == 7.4
    assert result['review_metadata']['manual_review_required']
    assert result['review_metadata']['status'] == 'provisional'
    assert result['factuality_audit']['verification_deferred']
    assert result['score_caps']


def test_manual_graph_scores_once_and_leaves_issues_without_automatic_revision(tmp_path, monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError('Independent audit unexpectedly called')
    monkeypatch.setattr(critic_utils, 'audit_thread', forbidden)
    folder = tmp_path / 'paper'
    folder.mkdir()
    paper = folder / 'paper.txt'
    paper.write_text('Methods and results. A reported finding.', encoding='utf-8')
    state = dict(fps=[paper], chunks=[], retrieved_chunks=[], chunk_size=1000, overlap=200,
                 startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, max_iterations=1,
                 manual_review=True, max_critic_iterations=5)
    writer, critic = Writer(), Critic([8], critical_first=True, needs_evidence_first=True)
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic,
        search_tool=search([]), checkpoint_path=tmp_path / 'checkpoint.db', memory_enabled=False))
    assert result['complete'] and result['critic_status'] == 'scored'
    assert result['critic_loop_status'] == 'manual_review'
    assert result['max_critic_iterations'] == result['critic_iteration'] == 0
    assert len(writer.drafts) == len(critic.inputs) == 1
    assert result['critic_review']['average_score'] == 6.8
    assert 'The primary endpoint needs correction.' in result['critic_review']['critical_issues']
    assert result['critic_review']['review_metadata']['status'] == 'provisional'
    assert not result.get('human_approved')


def test_manual_flag_is_frozen_in_plan_and_forces_no_correction_rounds(tmp_path, monkeypatch):
    captured = []
    def prepare(args):
        captured.append(args)
        return {'config': {'cases': []}, 'generated_trials': 0}
    monkeypatch.setattr(comparison, 'prepare', prepare)
    comparison.main(['plan', '--output', str(tmp_path), '--manual-review', '--critic-iterations', '4'])
    assert captured[0].manual_review and captured[0].critic_iterations == 0
    assert not comparison.build_parser().parse_args(['plan', '--output', str(tmp_path)]).manual_review
    assert AXA.build_arg_parser().parse_args(['--manual-review']).manual_review


def test_complete_manual_draft_is_available_for_scoring_even_after_critic_error(tmp_path):
    code = tmp_path / 'code'
    code.mkdir()
    (code / 'AXA.py').write_text('''
DEFAULT_THREAD_TASK = 'Explain paper.'
async def run_axa(state, **kwargs):
    assert state['manual_review']
    return {'complete': True, 'thread_posts': [{'text':'A complete post.'}]*8,
            'current_thread':'A complete thread.', 'critic_status':'error',
            'critic_error':'Critic output could not be parsed.'}
''', encoding='utf-8')
    config = {'code_root': str(code), 'endpoint': 'http://localhost:11434/v1',
              'embedding_model': 'unused', 'model': 'unused', 'request_timeout': 1,
              'sources': [], 'iterations': 1, 'retrieval_k': 5, 'system': 'axa_final',
              'manual_review': True}
    comparison.write_json(tmp_path / 'worker.json', config)
    response = subprocess.run([comparison.sys.executable, '-B', str(comparison.BASE / 'comparison_worker.py'),
        str(tmp_path / 'worker.json')], capture_output=True, text=True, timeout=30)
    assert response.returncode == 0, response.stderr
    generation = comparison.read_json(tmp_path / 'generation.json')
    assert generation['status'] == 'finished' and generation['complete']
    assert generation['manual_review_required'] and not generation['quality_approved']
    assert not generation['pipeline_success'] and generation['critic_error']
    assert (tmp_path / 'manual_review.md').exists()
