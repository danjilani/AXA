"""Plan a fresh thread from evidence and critic diagnosis, without the old draft."""

import json
from pathlib import Path
from typing import Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

BASE = Path(__file__).resolve().parents[1]


class OutlinePost(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    focus: str = Field(min_length=1, max_length=500)
    chunk_ids: list[str] = Field(max_length=20)


class RegenerationPlan(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    outline: list[OutlinePost] = Field(min_length=1, max_length=10)
    missing_evidence: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(max_length=8)


async def plan_fresh_thread(state, model, correction=None):
    planner = model.with_structured_output(RegenerationPlan, method='json_schema')
    evidence = state.get('retrieved_chunks', [])
    response = await planner.ainvoke([
        SystemMessage(content=(BASE / 'prompts' / 'thread_replanner.txt').read_text(encoding='utf-8')
                      + '\n\n' + (BASE / 'prompts' / 'thread_style.txt').read_text(encoding='utf-8')),
        HumanMessage(content=json.dumps({
            'task': state['task_prompt'], 'human_feedback': state.get('human_feedback'),
            'approved_writing_preferences': [{'category': p['category'], 'preference': p['preference']}
                                             for p in state.get('writing_preferences', [])],
            'critic_diagnosis': state.get('critic_feedback'),
            'thread_length': {'minimum': state.get('min_posts', 5), 'target': state.get('target_posts', 8),
                              'maximum': state.get('max_posts', 10)},
            'evidence': [{**chunk, 'fp': str(chunk['fp'])} for chunk in evidence],
            'plan_correction': correction,
        }, ensure_ascii=False)),
    ])
    plan = RegenerationPlan.model_validate(response)
    known_ids = {chunk['chunk_id'] for chunk in evidence}
    if any(not set(post.chunk_ids) <= known_ids for post in plan.outline):
        raise ValueError('Fresh outline cites chunk IDs outside the retrieved evidence.')
    if len(plan.outline) > state.get('max_posts', 10):
        raise ValueError('Fresh outline exceeds the maximum post count.')
    return plan.model_dump()
