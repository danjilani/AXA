"""Exercise real SQLite checkpoint storage without a hosted or local LLM."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import pytest
pytestmark = pytest.mark.usefixtures('scripted_critic_audit')

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import AXA


class CheckpointModel:
    def __init__(self, *, fail_draft=False, events_path=None, crash=False):
        self.fail_draft = fail_draft
        self.events_path = events_path
        self.crash = crash
        self.queries = []
        self.drafts = []

    def with_structured_output(self, schema, *, method):
        async def respond(messages):
            data = json.loads(messages[1].content)
            if schema.__name__ == 'ThreadCritique':
                return {**{name: {'score': 7, 'reason': 'Offline test assessment.', 'chunk_ids': []}
                           for name in ('results_relevance', 'paper_methodology', 'thread_organization', 'clarity', 'engagement')},
                        'opening_effective': True, 'opening_feedback': 'Clear test opening.',
                        'closing_effective': True, 'closing_feedback': 'Clear test takeaway.',
                        'voice_effective': True, 'voice_feedback': 'Conversational test voice.',
                        'suggested_revisions': [], 'critical_issues': [],
                        'evidence_limitations': 'Synthetic evidence only.'}
            if schema.__name__ == 'NextQuery':
                self.queries.append(data)
                record_event(self.events_path, 'query')
                return {'query_text': 'mortality', 'reason': 'Find the outcome.'}
            self.drafts.append(data)
            record_event(self.events_path, 'draft')
            if self.fail_draft:
                if self.crash:
                    # Only used in the disposable subprocess crash test.
                    os._exit(23)
                raise RuntimeError('Simulated interruption before draft completion')
            return {'posts': [{'text': 'The study measured mortality.', 'chunk_ids': ['M0']}],
                    'complete': True, 'reason': 'Covered the test task.'}
        return RunnableLambda(respond)


def record_event(path, event):
    if path is not None:
        with Path(path).open('a', encoding='utf-8') as output:
            output.write(event + '\n')


def fake_search(calls, events_path=None):
    async def search(arguments):
        calls.append(arguments)
        record_event(events_path, 'search')
        return [{'type': 'text', 'text': json.dumps({'chunk_id': 'M0'})}]
    return RunnableLambda(search)


@pytest.fixture
def workspace(monkeypatch):
    with TemporaryDirectory(prefix='.checkpoint-tests-', dir=Path(__file__).parent) as directory:
        folder = Path(directory)
        paper = folder / 'paper'
        paper.mkdir()
        path = paper / 'main.txt'
        path.write_text('The study measured mortality.', encoding='utf-8')
        monkeypatch.setattr(AXA, 'DEFAULT_CHECKPOINT_PATH', folder / 'checkpoints.db')
        yield folder, dict(fps=[path], chunks=[], retrieved_chunks=[], chunk_size=1000,
                           overlap=200, startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
                           max_iterations=2, min_posts=1, target_posts=1, max_critic_iterations=0)


async def read_state(database, thread_id):
    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        graph = AXA.axa_graph.compile(checkpointer=saver)
        return await graph.aget_state({'configurable': {'thread_id': thread_id}})


def test_new_thread_is_persisted(workspace):
    folder, initial = workspace
    calls = []
    result = asyncio.run(AXA.run_axa(initial, llm=CheckpointModel(), search_tool=fake_search(calls),
                                      thread_id='fresh'))
    saved = asyncio.run(read_state(folder / 'checkpoints.db', 'fresh'))
    assert result['complete'] and saved.next == ()
    assert saved.values['current_thread'] == result['current_thread']
    assert len(saved.values['chunks']) == len(calls) == 1


def test_resume_does_not_repeat_completed_steps(workspace):
    folder, initial = workspace
    calls = []
    first_model = CheckpointModel(fail_draft=True)
    with pytest.raises(RuntimeError, match='Simulated interruption'):
        asyncio.run(AXA.run_axa(initial, llm=first_model, search_tool=fake_search(calls),
                                 thread_id='resume'))
    saved = asyncio.run(read_state(folder / 'checkpoints.db', 'resume'))
    assert saved.next == ('gen_thread',)
    assert saved.values['iteration'] == 1
    assert len(first_model.queries) == len(calls) == 1
    second_model = CheckpointModel()
    result = asyncio.run(AXA.run_axa(initial, llm=second_model, search_tool=fake_search(calls),
                                      thread_id='resume'))
    assert result['complete'] and result['iteration'] == 1
    assert not second_model.queries and len(second_model.drafts) == 1
    assert len(calls) == len(result['fps']) == len(result['chunks']) == 1


def test_resume_with_none_recreates_model_client(workspace, monkeypatch):
    folder, initial = workspace
    calls = []
    created_models = []

    def create_model(name):
        assert name == 'offline-checkpoint-model'
        model = CheckpointModel(fail_draft=not created_models)
        created_models.append(model)
        return model

    monkeypatch.setattr(AXA, 'create_query_model', create_model)
    with pytest.raises(RuntimeError, match='Simulated interruption'):
        asyncio.run(AXA.run_axa(initial, model_name='offline-checkpoint-model',
                                 search_tool=fake_search(calls), thread_id='model-recreation'))
    result = asyncio.run(AXA.run_axa(None, model_name='offline-checkpoint-model',
                                      search_tool=fake_search(calls), thread_id='model-recreation'))
    assert len(created_models) == 2
    assert not created_models[1].queries and len(created_models[1].drafts) == 1
    assert len(calls) == 1 and result['complete']
    assert result['iteration'] == 1 and result['max_iterations'] == 2


def test_completed_thread_returns_saved_result_without_calls(workspace, monkeypatch):
    _, initial = workspace
    calls = []
    original = asyncio.run(AXA.run_axa(initial, llm=CheckpointModel(),
                                       search_tool=fake_search(calls), thread_id='done'))

    def unexpected_model(_):
        raise AssertionError('Completed threads must not recreate an unused model.')

    monkeypatch.setattr(AXA, 'create_query_model', unexpected_model)
    resumed = asyncio.run(AXA.run_axa(None, search_tool=fake_search(calls), thread_id='done'))
    assert resumed['current_thread'] == original['current_thread']
    assert len(resumed['chunks']) == len(resumed['fps']) == len(calls) == 1


def test_unknown_thread_cannot_resume_without_input(workspace):
    with pytest.raises(ValueError, match='No saved checkpoint'):
        asyncio.run(AXA.run_axa(None, thread_id='missing'))
    with pytest.raises(ValueError, match='thread_id is required'):
        asyncio.run(AXA.run_axa(None))


def test_distinct_threads_remain_isolated(workspace):
    folder, initial = workspace
    calls = []
    for thread_id in ('paper-one', 'paper-two'):
        result = asyncio.run(AXA.run_axa(initial, llm=CheckpointModel(),
                                          search_tool=fake_search(calls), thread_id=thread_id))
        assert len(result['fps']) == len(result['chunks']) == 1
    assert len(calls) == 2
    one = asyncio.run(read_state(folder / 'checkpoints.db', 'paper-one'))
    two = asyncio.run(read_state(folder / 'checkpoints.db', 'paper-two'))
    assert one.config['configurable']['thread_id'] != two.config['configurable']['thread_id']


def test_resume_rebuilds_mcp_session_when_retrieval_was_interrupted(workspace):
    _, initial = workspace

    async def unavailable_search(arguments):
        raise RuntimeError('Simulated retrieval interruption')

    with pytest.raises(RuntimeError, match='retrieval interruption'):
        asyncio.run(AXA.run_axa(initial, llm=CheckpointModel(),
                                 search_tool=RunnableLambda(unavailable_search), thread_id='mcp-resume'))
    model = CheckpointModel()
    before = set(BASE.glob('.axa-run-*'))
    result = asyncio.run(asyncio.wait_for(AXA.run_axa(
        None, llm=model, keyword_only=True, thread_id='mcp-resume'), timeout=30))
    assert not model.queries and len(model.drafts) == 1
    assert result['complete'] and result['retrieved_chunks'][0]['chunk_id'] == 'M0'
    assert set(BASE.glob('.axa-run-*')) == before


def test_checkpoint_survives_abrupt_process_exit(workspace):
    folder, _ = workspace
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--checkpoint-worker']
    failed = subprocess.run([*command, 'crash', str(folder)], cwd=BASE,
                            capture_output=True, text=True, timeout=20)
    assert failed.returncode == 23, failed.stdout + failed.stderr
    saved = asyncio.run(read_state(folder / 'process.db', 'cross-process'))
    assert saved.next == ('gen_thread',)
    resumed = subprocess.run([*command, 'resume', str(folder)], cwd=BASE,
                             capture_output=True, text=True, timeout=20)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    events = (folder / 'events.txt').read_text(encoding='utf-8').splitlines()
    assert events == ['query', 'search', 'draft', 'draft']
    saved = asyncio.run(read_state(folder / 'process.db', 'cross-process'))
    assert saved.next == () and saved.values['complete']
    assert saved.values['iteration'] == len(saved.values['chunks']) == len(saved.values['fps']) == 1


def checkpoint_worker(action, directory):
    folder = Path(directory)
    initial = dict(fps=[folder / 'paper' / 'main.txt'], chunks=[], retrieved_chunks=[],
                   chunk_size=1000, overlap=200,
                   startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, max_iterations=2,
                   min_posts=1, target_posts=1, max_critic_iterations=0)
    model = CheckpointModel(fail_draft=action == 'crash', crash=action == 'crash',
                            events_path=folder / 'events.txt')
    asyncio.run(AXA.run_axa(initial if action == 'crash' else None,
                             llm=model, search_tool=fake_search([], folder / 'events.txt'),
                             thread_id='cross-process', checkpoint_path=folder / 'process.db',
                             critic_enabled=False, memory_enabled=False))


if __name__ == '__main__' and sys.argv[1:2] == ['--checkpoint-worker']:
    checkpoint_worker(sys.argv[2], sys.argv[3])
