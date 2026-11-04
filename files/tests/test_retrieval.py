"""Offline retrieval checks, including a real MCP stdio round trip."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest
from langchain_core.embeddings import Embeddings
from langchain_mcp_adapters.client import MultiServerMCPClient

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from AXA import chunk_documents_lg, export_chunks
from retrieval_client import retrieve
from utils.retrieval_utils import MCPVectorDB


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        words = text.casefold().split()
        return [words.count('mortality'), words.count('tumor'), 0.1]


def chunk(chunk_id, text):
    return dict(fp='paper.txt', document_name='paper', source_relevance='Main',
                chunk_id=chunk_id, chunk_text=text)


@pytest.fixture
def documents():
    return [chunk('M0', 'mortality improved'), chunk('M1', 'tumor reduced'),
            chunk('M2', 'blood pressure measured')]


@pytest.fixture
def workspace_temp():
    with TemporaryDirectory(prefix='.retrieval-tests-', dir=Path(__file__).parent) as path:
        yield Path(path)


def test_searches_return_ids_and_readable_sources(documents):
    db = MCPVectorDB(TestEmbeddings())
    db.add_metachunks(documents)
    assert db.keyword_search('MORTALITY', k=1) == ['M0']
    assert db.semantic_search('mortality', k=1) == ['M0']
    assert db.hybrid_search('mortality', k=1) == ['M0']
    assert db.get_chunk('M0') == documents[0]


def test_additions_keep_both_indexes_consistent(documents):
    db = MCPVectorDB(TestEmbeddings())
    db.add_metachunks(documents)
    db.add_metachunks(documents)  # Identical data must not duplicate results.
    db.add_metachunks([chunk('S0', 'kidney function')])
    assert len(db.keyword_search('kidney', k=20)) == 4
    assert len(db.semantic_search('kidney', k=20)) == 4
    assert db.get_chunk('M0')['chunk_text'] == 'mortality improved'
    with pytest.raises(ValueError, match='Conflicting duplicate'):
        db.add_metachunks([chunk('M0', 'different findings')])


def test_missing_index_and_invalid_inputs(documents):
    db = MCPVectorDB(enable_semantic=False)
    with pytest.raises(ValueError, match='No chunks indexed'):
        db.keyword_search('results')
    with pytest.raises(ValueError, match='empty collection'):
        db.add_metachunks([])
    db.add_metachunks(documents)
    for k in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match='positive integer'):
            db.keyword_search('results', k=k)
    with pytest.raises(ValueError, match='non-empty string'):
        db.keyword_search('  ')
    with pytest.raises(ValueError, match='disabled'):
        db.semantic_search('results')
    with pytest.raises(ValueError, match='Unknown chunk'):
        db.get_chunk('missing')


def test_failed_embedding_keeps_previous_index(documents):
    class FailingEmbeddings(TestEmbeddings):
        fail = False

        def embed_documents(self, texts):
            if self.fail:
                raise RuntimeError('simulated embedding failure')
            return super().embed_documents(texts)

    embeddings = FailingEmbeddings()
    db = MCPVectorDB(embeddings)
    db.add_metachunks(documents)
    embeddings.fail = True
    with pytest.raises(RuntimeError, match='simulated'):
        db.add_metachunks([chunk('S0', 'kidney function')])
    assert db.hybrid_search('mortality', k=1) == ['M0']
    with pytest.raises(ValueError, match='Unknown chunk'):
        db.get_chunk('S0')


def test_ingestion_counter_and_export(workspace_temp):
    files = []
    for name in ('supplement_a.txt', 'supplement_b.txt'):
        path = workspace_temp / 'supplementary' / name
        path.parent.mkdir(exist_ok=True)
        path.write_text('A short scientific finding.', encoding='utf-8')
        files.append(path)
    state = dict(fps=files, chunks=[], retrieved_chunks=[], chunk_size=1000,
                 overlap=200, startidx=dict(main_idx=0, supp_idx=0, misc_idx=0))
    before = deepcopy(state)
    result = chunk_documents_lg(state)
    assert state == before
    assert [c['chunk_id'] for c in result['chunks']] == ['S0', 'S1']
    assert result['startidx']['supp_idx'] == 2
    output = workspace_temp / 'chunks.json'
    export_chunks(result['chunks'], output)
    assert isinstance(json.loads(output.read_text(encoding='utf-8'))[0]['fp'], str)


def test_mcp_tools_and_langgraph_client(workspace_temp, documents):
    path = workspace_temp / 'chunks.json'
    path.write_text(json.dumps(documents), encoding='utf-8')

    async def exercise():
        client = MultiServerMCPClient({'papers': {
            'command': sys.executable,
            'args': [str(BASE / 'retrieval_server.py'), '--chunks', str(path), '--keyword-only'],
            'transport': 'stdio',
        }})
        async with client.session('papers') as session:
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {'search_paper', 'get_chunk'}
            found = await session.call_tool('search_paper', {'query_text': 'mortality', 'k': 1})
            assert not found.isError and 'mortality improved' in str(found)
            read = await session.call_tool('get_chunk', {'chunk_id': 'M0'})
            assert not read.isError and 'paper.txt' in str(read)
            missing = await session.call_tool('get_chunk', {'chunk_id': 'unknown'})
            assert missing.isError
            invalid = await session.call_tool('search_paper', {'query_text': 'results', 'k': 0})
            assert invalid.isError
        result = await retrieve('mortality', chunks_path=path, k=1, keyword_only=True)
        assert result['evidence'][0]['chunk_text'] == 'mortality improved'
        assert result['evidence'][0]['chunk_id'] == 'M0'

    asyncio.run(asyncio.wait_for(exercise(), timeout=45))
