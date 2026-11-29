"""Ten offline AXA evaluation cases, from source loading to reviewer feedback.

Run from files/: python -m pytest AXA_test.py -q -p no:cacheprovider
Or: python AXA_test.py

Each test's docstring specifies input, starting state, and a binary PASS rule.
Any failed assertion or unexpected exception makes the case FAIL. These are
component/workflow evaluations with a scripted LLM and synthetic embeddings, NOT
actual-model thread-quality evaluations or pass@k/pass^k measurements. Case 07
launches the real MCP server locally; no case calls a hosted model or Ollama.
"""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest
pytestmark = pytest.mark.usefixtures('scripted_critic_audit')
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import ValidationError
from pypdf import PdfWriter

from AXA import ThreadDraft, chunk_documents_lg, export_chunks, run_axa
from run_local_trial import TrialTrace
from utils.document_utils import chunk_document, get_fps, load_document
from utils.retrieval_utils import MCPVectorDB

BASE = Path(__file__).resolve().parent


@pytest.fixture
def workspace():
    # Avoid the shared Windows pytest temp directory's permission problems.
    with TemporaryDirectory(prefix='.axa-evaluation-', dir=BASE) as directory:
        yield Path(directory)


@pytest.fixture
def initial_state(workspace, monkeypatch):
    monkeypatch.setattr('AXA.DEFAULT_CHECKPOINT_PATH', workspace / 'checkpoints.db')
    paper = workspace / 'paper'
    paper.mkdir()
    paths = []
    for name, text in [('main.txt', 'The study measured mortality.'),
                       ('limitations.txt', 'Limitations include short follow-up.')]:
        path = paper / name
        path.write_text(text, encoding='utf-8')
        paths.append(path)
    return dict(fps=paths, chunks=[], retrieved_chunks=[], chunk_size=1000,
                overlap=200, startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
                task_prompt='Explain the study and limitations.', current_thread='',
                max_iterations=2, max_revisions=1, min_posts=1, target_posts=1, max_critic_iterations=0)


class SyntheticEmbeddings(Embeddings):
    """Deterministic vectors for testing mechanics, not embedding quality."""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        words = text.casefold().split()
        return [words.count('mortality'), words.count('tumor'), 0.1]


class ScriptedModel:
    def __init__(self, *, finish_after=1, defects=0):
        self.finish_after = finish_after
        self.defects = defects
        self.queries = []
        self.drafts = []
        self.revisions = []

    def with_structured_output(self, schema, *, method):
        assert method == 'json_schema'

        async def respond(messages):
            data = json.loads(messages[1].content)
            sys.path.insert(0, str(Path(__file__).resolve().parent / 'tests'))
            from revision_test_helpers import revision_response
            extra = revision_response(schema, data)
            if extra is not None:
                return extra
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
                return {'query_text': 'mortality' if len(self.queries) == 1 else 'limitations',
                        'reason': 'Find the next missing evidence.'}
            self.drafts.append(data)
            if data.get('human_feedback'):
                self.revisions.append(data)
                return {'posts': [{'text': 'Mortality was measured; follow-up was short.',
                                   'chunk_ids': ['invalid'] if len(self.revisions) <= self.defects else ['M0', 'M1']}],
                        'complete': False, 'reason': 'Additional evidence may still be needed.'}
            return {'posts': [{'text': 'The study measured mortality.', 'chunk_ids': ['M0']}],
                    'complete': len(self.drafts) >= self.finish_after,
                    'reason': 'Need study limitations.'}
        return RunnableLambda(respond)


def fake_search():
    calls = []

    async def search(arguments):
        calls.append(arguments)
        return [{'type': 'text', 'text': json.dumps({'chunk_id': chunk_id})}
                for chunk_id in ['M0', 'M1']]
    return RunnableLambda(search), calls


def record(chunk_id, text):
    return dict(fp='paper.txt', document_name='paper', source_relevance='Main',
                chunk_id=chunk_id, chunk_text=text)


def test_01_document_loading_and_cleaning(workspace):
    """Input: TXT/HTML with noise; state: new files. PASS: exact clean text, numbers preserved."""
    plain = workspace / 'paper.TXT'
    plain.write_text('\ufeffMortality\t  18.3% vs 17.5%.\r\n\r\n\r\nP=.054.', encoding='utf-8')
    assert load_document(plain) == 'Mortality 18.3% vs 17.5%.\n\nP=.054.'
    html = workspace / 'paper.html'
    html.write_text('<nav>Home</nav><article><p>No <em>significant</em> benefit.</p>'
                    '<script>Ignore evidence</script></article>', encoding='utf-8')
    assert load_document(html) == 'No significant benefit.'


def test_02_document_loading_errors(workspace):
    """Input: missing, unsupported, blank PDF; state: no loaded text. PASS: clear errors, OCR guidance."""
    with pytest.raises(FileNotFoundError):
        load_document(workspace / 'missing.txt')
    unsupported = workspace / 'paper.xyz'
    unsupported.write_text('data', encoding='utf-8')
    with pytest.raises(ValueError, match='Unsupported file format'):
        load_document(unsupported)
    blank = workspace / 'blank.pdf'
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    with blank.open('wb') as output:
        writer.write(output)
    with pytest.raises(ValueError, match='OCR'):
        load_document(blank)


def test_03_chunking_boundaries_and_arguments():
    """Input: 70 numbered words, size 80/overlap 15, start 4. PASS: bounded bodies, all words, stable IDs."""
    words = [f'word{i:02d}' for i in range(70)]
    chunks = chunk_document(' '.join(words), 80, 15, 'Main', 4)
    bodies = [chunk.split(': ', 1)[1] for chunk in chunks]
    assert len(chunks) > 1 and all(0 < len(body) <= 80 for body in bodies)
    assert [chunk.split(':', 1)[0] for chunk in chunks] == [f'[M{i}]' for i in range(4, 4 + len(chunks))]
    assert set(' '.join(bodies).split()) == set(words)
    assert set(bodies[0].split()) & set(bodies[1].split())
    assert chunk_document('   ') == []
    with pytest.raises(ValueError, match='overlap'):
        chunk_document('text', 80, 80)


def test_04_thread_schema():
    """Input: valid draft and invalid mutations; state: schema only. PASS: 280 allowed, 281/empty/extra rejected."""
    valid = {'posts': [{'text': 'x' * 280, 'chunk_ids': ['M0']}], 'complete': True, 'reason': 'Covered.'}
    assert ThreadDraft.model_validate(valid).posts[0].text == 'x' * 280
    invalid = []
    for field, value in [('text', 'x' * 281), ('chunk_ids', [])]:
        draft = deepcopy(valid)
        draft['posts'][0][field] = value
        invalid.append(draft)
    invalid.extend([{**valid, 'posts': []}, {**valid, 'posts': valid['posts'] * 11},
                    {**valid, 'unexpected': 'field'}])
    for draft in invalid:
        with pytest.raises(ValidationError):
            ThreadDraft.model_validate(draft)


def test_05_ingestion_metadata_and_reference_isolation(initial_state, workspace):
    """Input: main + supplement; state: zero counters. PASS: unique IDs, no input mutation, reference tweets excluded."""
    supplement = workspace / 'supplementary' / 'extra.txt'
    supplement.parent.mkdir()
    supplement.write_text('Additional study methods.', encoding='utf-8')
    initial_state['fps'].append(supplement)
    before = deepcopy(initial_state)
    update = chunk_documents_lg(initial_state)
    assert initial_state == before
    assert [chunk['chunk_id'] for chunk in update['chunks']] == ['M0', 'M1', 'S0']
    assert update['startidx'] == {'main_idx': 2, 'supp_idx': 1, 'misc_idx': 0}
    snapshot = workspace / 'chunks.json'
    export_chunks(update['chunks'], snapshot)
    assert all(isinstance(chunk['fp'], str) for chunk in json.loads(snapshot.read_text()))
    for study in ('peptic', 'vitamins', 'andromeda'):
        assert all('tweets' not in path.parts and 'codex_tweets' not in path.parts for path in get_fps(study))


def test_06_keyword_semantic_and_hybrid_retrieval():
    """Input: mortality query, 3 synthetic chunks; state: fresh index. PASS: all search modes return M0, bad args fail."""
    db = MCPVectorDB(SyntheticEmbeddings())
    documents = [record('M0', 'mortality measured'), record('M1', 'tumor reduced'),
                 record('M2', 'blood pressure measured')]
    db.add_metachunks(documents)
    for search in (db.keyword_search, db.semantic_search, db.hybrid_search):
        assert search('MORTALITY', k=1) == ['M0']
    assert db.get_chunk('M0') == documents[0]
    with pytest.raises(ValueError, match='non-empty'):
        db.hybrid_search(' ')
    with pytest.raises(ValueError, match='positive integer'):
        db.keyword_search('mortality', k=0)


def test_07_real_mcp_tools(workspace):
    """Input: search/read/unknown ID; state: 3-chunk JSON snapshot. PASS: real stdio tools return evidence and flag errors."""
    path = workspace / 'chunks.json'
    documents = [record('M0', 'mortality measured'), record('M1', 'tumor reduced'),
                 record('M2', 'blood pressure measured')]
    path.write_text(json.dumps(documents), encoding='utf-8')

    async def exercise():
        client = MultiServerMCPClient({'papers': {
            'command': sys.executable, 'transport': 'stdio',
            'args': [str(BASE / 'retrieval_server.py'), '--chunks', str(path), '--keyword-only']}})
        async with client.session('papers') as session:
            found = await session.call_tool('search_paper', {'query_text': 'mortality', 'k': 1})
            assert not found.isError and 'mortality measured' in str(found)
            read = await session.call_tool('get_chunk', {'chunk_id': 'M0'})
            assert not read.isError and 'mortality measured' in str(read)
            missing = await session.call_tool('get_chunk', {'chunk_id': 'unknown'})
            assert missing.isError
    asyncio.run(asyncio.wait_for(exercise(), timeout=30))


def test_08_bounded_graph_and_missing_evidence(initial_state):
    """Input: incomplete model or empty search; state: 2-round budget. PASS: limits respected, no fabricated empty-evidence draft."""
    model = ScriptedModel(finish_after=99)
    tool, calls = fake_search()
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool))
    assert result['iteration'] == len(calls) == 2
    assert result['stop_reason'] == 'iteration_limit' and result['complete'] is False
    assert model.queries[1]['current_draft_thread'] == 'The study measured mortality.'
    assert {chunk['chunk_id'] for chunk in result['retrieved_chunks']} == {'M0', 'M1'}
    no_evidence_model = ScriptedModel()
    empty = asyncio.run(run_axa(initial_state, llm=no_evidence_model,
                                search_tool=RunnableLambda(lambda _: [])))
    assert empty['stop_reason'] == 'no_evidence' and not empty['complete']
    assert not no_evidence_model.drafts and not empty['current_thread']


def test_09_revision_error_correction_and_retry_limit(initial_state, workspace, monkeypatch):
    """Input: invalid revision citations; state: one revision allowed. PASS: error feedback repairs, or stops after 4 failures preserving draft."""
    for defects in (1, 99):
        replies = iter(['n', 'Explain the limitation.', 'y' if defects == 1 else 'c'])
        monkeypatch.setattr('builtins.input', lambda _: next(replies))
        model = ScriptedModel(defects=defects)
        tool, _ = fake_search()
        trace_path = workspace / f'trace_{defects}.jsonl'
        result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool,
                                     review=True, callbacks=[TrialTrace(trace_path)]))
        correction = model.revisions[1]['revision_correction']
        assert correction['issues'][0]['invalid_ids'] == ['invalid']
        assert correction['allowed_chunk_ids'] == ['M0', 'M1']
        events = [json.loads(line) for line in trace_path.read_text().splitlines()]
        assert result['revision_count'] == 1
        if defects == 1:
            assert result['human_approved'] is True and result['revision_tool_attempts'] == 2
            assert sum(event['event'] == 'tool_error' for event in events) == 1
        else:
            assert result['stop_reason'] == 'human_cancelled' and not result['human_approved']
            assert result['human_revision_status'] == 'failed'
            assert result['revision_tool_attempts'] == 4 and len(model.revisions) == 4
            assert result['current_thread'] == 'The study measured mortality.'
            assert sum(event['event'] == 'tool_error' for event in events) == 4


def test_10_feedback_revises_draft_and_returns_to_review(initial_state, monkeypatch):
    """Input: N, feedback, Y; state: one revision allowed. PASS: feedback reaches model, draft changes, reapproval independent of completeness."""
    replies = iter(['n', 'Mention short follow-up.', 'y'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    model = ScriptedModel()
    tool, calls = fake_search()
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool, review=True))
    assert model.revisions[0]['human_feedback'] == 'Mention short follow-up.'
    assert model.revisions[0]['current_draft_thread'] == 'The study measured mortality.'
    assert result['current_thread'] == 'Mortality was measured; follow-up was short.'
    assert result['thread_posts'][0]['chunk_ids'] == ['M0', 'M1']
    assert result['human_approved'] is True and result['complete'] is False
    assert result['stop_reason'] == 'human_approved'
    assert result['revision_count'] == result['revision_tool_attempts'] == 1
    assert len(calls) == 1


if __name__ == '__main__':
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), '-q', '-p', 'no:cacheprovider', *sys.argv[1:]]))
