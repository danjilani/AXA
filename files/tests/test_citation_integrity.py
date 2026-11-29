"""Restrict decoding and runtime acceptance to the exact supplied evidence."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import AXA
from revision_test_helpers import revision_response


def state():
    chunk = {'chunk_id': 'M12', 'chunk_text': 'The study measured mortality.', 'fp': 'paper.txt'}
    return {'retrieved_chunks': [chunk], 'task_prompt': 'Explain the paper.',
            'current_thread': 'The study measured mortality.',
            'thread_posts': [{'text': 'The study measured mortality.', 'chunk_ids': ['M12']}],
            'iteration': 1, 'max_iterations': 1, 'min_posts': 1, 'max_posts': 10,
            'human_feedback': 'Clarify.', 'regeneration_plan': {'outline': [
                {'focus': 'Explain the endpoint.', 'chunk_ids': ['M12']}], 'missing_evidence': []}}


def output(ids):
    return {'posts': [{'text': 'Mortality was the outcome measured.', 'chunk_ids': ids}],
            'complete': True, 'reason': 'Covered the supplied evidence.'}


@pytest.mark.parametrize('allowed', [['M12'], ['M12', 'S8']])
def test_decoding_schema_restricts_ids_and_still_validates_at_runtime(allowed):
    schema = AXA.draft_schema_for_evidence([{'chunk_id': value} for value in allowed])
    post = schema.model_json_schema()['$defs']['ThreadPost']
    items = post['properties']['chunk_ids']['items']
    assert (items.get('enum') or [items['const']]) == sorted(allowed)
    assert schema.model_validate(output(allowed)).posts[0].chunk_ids == allowed
    with pytest.raises(ValidationError):
        schema.model_validate(output(['M99']))
    with pytest.raises(ValidationError):
        schema.model_validate(output([]))
    assert 'maxLength' not in post['properties']['text']


def test_schema_whitelist_is_scoped_to_each_call():
    first = AXA.draft_schema_for_evidence([{'chunk_id': 'M12'}])
    second = AXA.draft_schema_for_evidence([{'chunk_id': 'S8'}])
    assert first.model_validate(output(['M12']))
    with pytest.raises(ValidationError):
        second.model_validate(output(['M12']))


@pytest.mark.parametrize('mode', ['initial', 'revision', 'regeneration'])
@pytest.mark.parametrize('provider_validates', [True, False])
def test_invalid_citation_is_corrected_without_reassigning_or_mutating_evidence(mode, provider_validates):
    class Writer:
        def __init__(self):
            self.inputs = []

        def with_structured_output(self, schema, *, method):
            async def respond(messages):
                data = json.loads(messages[1].content)
                extra = revision_response(schema, data)
                if extra is not None:
                    return extra
                self.inputs.append(data)
                assert data['allowed_chunk_ids'] == ['M12']
                assert [chunk['chunk_id'] for chunk in data['evidence']] == ['M12']
                if mode != 'regeneration':
                    assert data['current_posts'][0]['chunk_ids'] == ['M12']
                if len(self.inputs) == 1:
                    rejected = output(['M99'])
                    return schema.model_validate(rejected) if provider_validates else rejected
                correction = data['revision_correction']
                assert correction['allowed_chunk_ids'] == ['M12']
                assert 'M99' in json.dumps(correction['issues'])
                constrained = correction['required_schema']['$defs']['ThreadPost']
                assert constrained['properties']['chunk_ids']['items']['const'] == 'M12'
                return output(['M12'])
            return RunnableLambda(respond)

    original = state()
    before = deepcopy(original)
    model = Writer()
    runtime = SimpleNamespace(context=AXA.AXAContext(llm=model))
    if mode == 'initial':
        result = asyncio.run(AXA.gen_thread(original, runtime))
    else:
        result = asyncio.run(AXA.invoke_revision_tool(original, runtime, {}, 'Clarify.',
                             automatic=mode == 'regeneration', regenerate=mode == 'regeneration'))
    assert len(model.inputs) == 2
    assert result['thread_posts'][0]['chunk_ids'] == ['M12']
    assert original == before


def test_invalid_citations_are_never_silently_replaced_after_retries():
    class UnreliableWriter:
        def with_structured_output(self, schema, *, method):
            return RunnableLambda(lambda messages: revision_response(schema, json.loads(messages[1].content))
                                  or output(['M99']))
    original = state()
    before = deepcopy(original)
    runtime = SimpleNamespace(context=AXA.AXAContext(llm=UnreliableWriter()))
    result = asyncio.run(AXA.invoke_revision_tool(original, runtime, {}, 'Clarify.'))
    assert result['revision_tool_attempts'] == 4
    assert 'M99' in result['revision_error']
    assert 'thread_posts' not in result
    assert original == before
