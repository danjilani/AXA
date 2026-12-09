"""Browser API and real graph review wiring, without external model calls."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

import AXA
import axa_web as web


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'RUNS', tmp_path / 'runs')
    monkeypatch.setattr(web, 'JOBS', {})
    monkeypatch.setattr(web, 'MEMORY_PATH', tmp_path / 'preferences.sqlite')
    with TestClient(web.app, base_url='http://localhost') as client:
        yield client


def test_home_and_defaults_do_not_expose_api_keys(client, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-secret-never-return')
    assert client.get('/').status_code == 200
    response = client.get('/api/config')
    assert response.status_code == 200
    assert 'test-secret-never-return' not in response.text
    assert response.json()['defaults']['target_posts'] == 8
    assert client.get('/static/app.js').status_code == 200


def test_example_evidence_numbering_and_readonly_review(client):
    run_id = client.post('/api/demo').json()['id']
    data = client.get('/api/runs/' + run_id).json()
    assert data['demo'] is True and data['posts'] and data['evidence']
    assert data['posts'][0]['text'].startswith('[1/')
    assert data['posts'][0]['character_count'] == len(data['posts'][0]['text'])
    assert all('fp' not in c for c in data['evidence'])
    assert client.post(f'/api/runs/{run_id}/action', json={'action': 'revise', 'feedback': 'Change it'}).status_code == 409
    assert client.get(f'/api/runs/{run_id}/download').status_code == 200


def test_local_origin_and_host_protection(client):
    assert client.get('/api/config', headers={'Host': 'attacker.example'}).status_code == 400
    assert client.post('/api/demo', headers={'Origin': 'https://attacker.example'}).status_code == 403
    assert client.get('/api/runs', headers={'Sec-Fetch-Site': 'cross-site'}).status_code == 403
    assert client.post('/api/demo', headers={'Origin': 'http://localhost'}).status_code == 201


@pytest.mark.parametrize('settings', [{'overlap': 1000}, {'mode': 'invalid'}, {'endpoint': 'file:///tmp'},
                                    {'endpoint': 'http://user:password@localhost'}, {'target_posts': 20}])
def test_invalid_settings_rejected(client, settings):
    response = client.post('/api/runs', data={'settings': json.dumps(settings), 'roles': '["paper"]'},
                           files={'files': ('paper.txt', b'Paper contents', 'text/plain')})
    assert response.status_code == 422


def test_upload_roles_and_types_are_validated(client):
    assert client.post('/api/runs', data={'settings': '{}', 'roles': '[]'}).status_code == 400
    assert client.post('/api/runs', data={'roles': '["paper"]'},
                       files={'files': ('paper.exe', b'No executable uploads')}).status_code == 400
    assert client.post('/api/runs', data={'roles': '["supplementary"]'},
                       files={'files': ('paper.txt', b'Supplement only')}).status_code == 400


def test_total_upload_limit_enforced_on_actual_body(client, monkeypatch):
    monkeypatch.setattr(web, 'MAX_UPLOAD', 100)
    assert client.post('/api/runs', files={'files': ('paper.txt', b'x' * 101)}).status_code == 413


def test_upload_is_sanitized_and_review_acceptance_saves_thread(client, monkeypatch):
    async def fake_run(initial, **kwargs):
        assert kwargs['review'] is True and kwargs['memory_enabled'] is True
        assert kwargs['mcp_environment']['OPENAI_EMBEDDING_MODEL'] == 'embeddinggemma'
        assert all(Path(fp).is_relative_to(web.RUNS) for fp in initial['fps'])
        assert 'paper' in initial['fps'][0].parts
        state = {**initial, 'thread_posts': [{'text': 'A supported result.', 'chunk_ids': ['M0']}],
                 'current_thread': 'A supported result.',
                 'retrieved_chunks': [{'chunk_id': 'M0', 'chunk_text': 'Source result.'}], 'revision_count': 0}
        answer = await kwargs['review_handler'](state)
        return {**state, **answer}
    monkeypatch.setattr(web.AXA, 'run_axa', fake_run)
    created = client.post('/api/runs', data={'roles': '["paper"]'},
                          files={'files': ('../../paper.txt', b'Trial methods and results.')})
    assert created.status_code == 201, created.text
    run_id = created.json()['id']
    for _ in range(100):
        data = client.get('/api/runs/' + run_id).json()
        if data['status'] == 'awaiting_review':
            break
    assert data['status'] == 'awaiting_review'
    assert client.get(f'/api/runs/{run_id}/download').status_code == 409
    assert client.post(f'/api/runs/{run_id}/action', json={'action': 'revise', 'feedback': ' '}).status_code == 400
    assert client.post(f'/api/runs/{run_id}/action', json={'action': 'accept'}).status_code == 200
    for _ in range(100):
        if client.get('/api/runs/' + run_id).json()['status'] == 'accepted':
            break
    assert client.get('/api/runs/' + run_id).json()['status'] == 'accepted'
    assert '[1/1] A supported result.' in client.get(f'/api/runs/{run_id}/download').text
    assert (web.RUNS / run_id / 'thread.md').exists()
    assert (web.RUNS / run_id / 'uploads/paper/00-paper.txt').exists()


def test_graph_review_adapter_never_reads_terminal(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda *args: pytest.fail('Browser review read terminal input'))
    async def review(state):
        return {'review_decision': 'revise', 'human_feedback': 'Improve the closing.'}
    runtime = SimpleNamespace(context=AXA.AXAContext(review_enabled=True, review_handler=review))
    result = asyncio.run(AXA.dispatch_human_review({}, runtime))
    assert result['review_decision'] == 'revise'
    assert AXA.dispatch_human_revision(result, runtime)['human_feedback'] == 'Improve the closing.'
    with pytest.raises(ValueError, match='feedback'):
        AXA.dispatch_human_revision({}, runtime)


def test_persisted_interrupted_run_is_resumable(client):
    job = web.Job('a' * 32, web.Settings(), 'Interrupted paper')
    job.state = {'thread_posts': []}
    job.status = 'awaiting_review'
    job.persist()
    recovered = client.get('/api/runs/' + job.id).json()
    assert recovered['status'] == 'paused'
    assert recovered['title'] == 'Interrupted paper'
    assert client.post(f'/api/runs/{job.id}/action', json={'action': 'resume'}).status_code == 409


def test_unknown_run_and_path_traversal_are_not_read(client):
    assert client.get('/api/runs/not-a-run').status_code == 404
    assert client.get('/api/runs/' + 'b' * 32).status_code == 404


@pytest.mark.parametrize('save', [False, True])
def test_web_memory_consent_is_separate_from_acceptance(client, monkeypatch, save):
    async def fake_run(initial, **kwargs):
        assert kwargs['memory_enabled'] is True and kwargs['memory_path'] == web.MEMORY_PATH
        state = {**initial, 'human_approved': True, 'human_revision_status': 'verified',
                 'thread_posts': [{'text': 'An accepted result.', 'chunk_ids': ['M0']}],
                 'current_thread': 'An accepted result.', 'preference_memory_status': 'proposed',
                 'preference_proposals': [{'proposal_id': 'p1', 'category': 'tone',
                    'preference': 'Use plain language.', 'feedback_quote': 'Simplify the wording.',
                    'rationale': 'Reusable style preference.'}]}
        return {**state, **await kwargs['preference_handler'](state)}
    monkeypatch.setattr(web.AXA, 'run_axa', fake_run)
    response = client.post('/api/runs', data={'roles': '["paper"]'},
                           files={'files': ('paper.txt', b'Test source text.')})
    run_id = response.json()['id']
    for _ in range(100):
        data = client.get('/api/runs/' + run_id).json()
        if data['status'] == 'awaiting_memory':
            break
    assert data['status'] == 'awaiting_memory' and data['approved'] is True
    assert not web.MEMORY_PATH.exists()
    assert client.get(f'/api/runs/{run_id}/download').status_code == 200
    bad = client.post(f'/api/runs/{run_id}/action', json={
        'action': 'memory', 'choices': [{'proposal_id': 'unknown', 'action': 'save'}]})
    assert bad.status_code == 400 and not web.MEMORY_PATH.exists()
    choices = [{'proposal_id': 'p1', 'action': 'save', 'preference': 'Explain jargon.'}] if save else []
    assert client.post(f'/api/runs/{run_id}/action', json={'action': 'memory', 'choices': choices}).status_code == 200
    for _ in range(100):
        data = client.get('/api/runs/' + run_id).json()
        if data['status'] == 'accepted':
            break
    assert data['status'] == 'accepted'
    preferences = client.get('/api/preferences').json()['preferences']
    assert len(preferences) == (1 if save else 0)
    if save:
        assert preferences[0]['preference'] == 'Explain jargon.'
    assert data['memory']['status'] == ('saved' if save else 'declined')
    assert client.post(f'/api/runs/{run_id}/action', json={'action': 'memory', 'choices': choices}).status_code == 409


def test_preferences_can_be_edited_and_deleted_in_settings(client):
    from utils.preference_utils import save_preference
    save_preference(web.MEMORY_PATH, {'proposal_id': 'saved-1', 'category': 'tone',
                    'preference': 'Use plain language.', 'feedback_quote': 'Simplify.'})
    assert len(client.get('/api/preferences').json()['preferences']) == 1
    assert client.post('/api/preferences', json={'action': 'edit', 'id': 'saved-1',
                       'preference': ' '}).status_code == 400
    response = client.post('/api/preferences', json={'action': 'edit', 'id': 'saved-1',
                           'preference': 'Explain technical terms.'})
    assert response.json()['preferences'][0]['preference'] == 'Explain technical terms.'
    assert client.post('/api/preferences', json={'action': 'delete', 'id': 'invented'}).status_code == 404
    assert client.post('/api/preferences', json={'action': 'delete', 'id': 'saved-1'}).json()['preferences'] == []
    assert client.post('/api/preferences', json={'action': 'save', 'preference': 'Unapproved new preference'}).status_code == 400


def test_legacy_runs_keep_memory_disabled(client):
    job = web.Job('c' * 32, web.Settings(), 'Old run')
    job.state = {}
    job.persist()
    path = job.folder / 'run.json'
    saved = json.loads(path.read_text(encoding='utf-8'))
    saved['settings'].pop('memory_enabled')
    path.write_text(json.dumps(saved), encoding='utf-8')
    assert client.get('/api/runs/' + job.id).json()['memory']['enabled'] is False
