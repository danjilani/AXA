"""Repair only overlong posts, preserving all other posts and citation identities."""
from collections import Counter
from copy import deepcopy
import json

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from utils.factuality_utils import number_tokens
from utils.post_utils import omit_decoding_length_limit, post_boundary_problems
from utils.thread_display import number_posts, post_body


class PostLengthRepair(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=280, json_schema_extra=omit_decoding_length_limit)


async def repair_overlong_posts(output, evidence, model):
    """One bounded repair per offending post; outer graph retains its retry budget.

    Never truncate, split, alter citations, or accept a number-changing rewrite.
    A failed repair raises and leaves the previous accepted graph state intact.
    """
    data = output.model_dump() if isinstance(output, BaseModel) else deepcopy(output)
    if not isinstance(data, dict) or not isinstance(data.get('posts'), list):
        return output
    posts = data['posts']
    if not posts or any(not isinstance(p, dict) or not isinstance(p.get('text'), str) for p in posts):
        return output
    for index, formatted in enumerate(number_posts(posts)):
        if formatted['within_limit']:
            continue
        post = posts[index]
        original = post_body(post['text'])
        budget = formatted['body_character_limit']
        response = await model.with_structured_output(PostLengthRepair, method='json_schema').ainvoke([
            SystemMessage(content='Shorten ONLY this post into complete sentences. Return only text. '
                          'Preserve its scientific claims, every numeric value, units, group ordering, '
                          'negation, uncertainty and qualifications. Do not add facts, numbering, '
                          'citations, confidence intervals or extra numerical values. Remove redundant wording. '
                          'Use at most 35 words, aiming below the supplied target character count; '
                          'never cut a sentence. This is copy editing, not another paper summary.'),
            HumanMessage(content=json.dumps({'post_number': index + 1,
                'text': original, 'current_body_characters': len(original),
                'maximum_body_characters': budget, 'target_body_characters': max(1, min(200, budget - 25)),
                'protected_numeric_values': number_tokens(original)},
                default=str, ensure_ascii=False))])
        repaired = PostLengthRepair.model_validate(response).text
        if len(repaired) > budget:
            raise ValueError(f'Length repair for post {index + 1} still exceeds its {budget}-character body limit')
        if Counter(number_tokens(original)) != Counter(number_tokens(repaired)):
            raise ValueError(f'Length repair for post {index + 1} changed numeric claims')
        if post_boundary_problems(repaired):
            raise ValueError(f'Length repair for post {index + 1} returned an incomplete sentence')
        post['text'] = repaired
    return data
