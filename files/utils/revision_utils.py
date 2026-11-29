"""Verify human edits against a fixed checklist and the candidate's cited passages."""

import hashlib
import json
from pathlib import Path
import re
from typing import Literal, Annotated

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

BASE = Path(__file__).resolve().parents[1]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class RevisionRequirement(StrictModel):
    request: str = Field(min_length=1, max_length=800)
    feedback_quote: str = Field(min_length=1, max_length=1500)
    post_numbers: list[Annotated[int, Field(strict=True, ge=1, le=10)]] = Field(max_length=10)
    requires_change: bool = Field(strict=True)


class RevisionChecklist(StrictModel):
    requirements: list[RevisionRequirement] = Field(min_length=1, max_length=12)


class RequirementCheck(StrictModel):
    requirement_id: str = Field(min_length=1)
    status: Literal['met', 'unmet', 'blocked']
    explanation: str = Field(min_length=1, max_length=1200)


class EvidenceQuote(StrictModel):
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=1500)


class PostEvidenceCheck(StrictModel):
    post_number: int = Field(strict=True, ge=1, le=10)
    has_factual_claims: bool = Field(strict=True)
    supported: bool = Field(strict=True)
    explanation: str = Field(min_length=1, max_length=1500)
    evidence: list[EvidenceQuote] = Field(max_length=10)


class RevisionVerification(StrictModel):
    requirements: list[RequirementCheck] = Field(min_length=1, max_length=12)
    post_checks: list[PostEvidenceCheck] = Field(max_length=10)


def numbered(posts):
    return [{**post, 'post_number': index} for index, post in enumerate(posts, 1)]


def explicit_targets(feedback, count):
    """Conservative backstop for explicit positions; semantic requests use the planner."""
    targets = set()
    for match in re.finditer(r'\bposts?\s*#?\s*(\d+(?:\s*(?:,|and|&)\s*\d+)*)', feedback, re.I):
        targets.update(int(value) for value in re.findall(r'\d+', match[1]))
    if re.search(r'\b(opening|introduction|intro|first post)\b', feedback, re.I):
        targets.add(1)
    if re.search(r'\b(closing|conclusion|final post|last post)\b', feedback, re.I):
        targets.add(count)
    return sorted(targets)


async def build_revision_checklist(state, model, config=None):
    """Create once per human request, never replan against unsuccessful candidates."""
    posts = state['thread_posts']
    targets = explicit_targets(state['human_feedback'], len(posts))
    if any(not 1 <= value <= len(posts) for value in targets):
        raise ValueError(f'Feedback references posts outside the current thread: {targets}; valid range 1–{len(posts)}.')
    planner = model.with_structured_output(RevisionChecklist, method='json_schema')
    correction = None
    for attempt in range(4):
        try:
            result = await planner.ainvoke([
                SystemMessage(content=(BASE / 'prompts' / 'human_revision_planner.txt').read_text(encoding='utf-8')),
                HumanMessage(content=json.dumps({'feedback': state['human_feedback'],
                    'before_posts': numbered(posts), 'validation_correction': correction}, ensure_ascii=False)),
            ], config=config)
            plan = RevisionChecklist.model_validate(result).model_dump()
            for item in plan['requirements']:
                if ' '.join(item['feedback_quote'].split()).casefold() not in ' '.join(state['human_feedback'].split()).casefold():
                    raise ValueError('Every checklist item must quote the actual human feedback, not the draft.')
                if not item['requires_change'] and not re.search(
                        r"\b(keep|preserve|retain|leave|unchanged|maintain|do not|don't|avoid)\b",
                        item['feedback_quote'], re.I):
                    raise ValueError('Do not invent preservation instructions absent from the quoted human request.')
                if any(type(value) is not int or not 1 <= value <= len(posts) for value in item['post_numbers']):
                    raise ValueError('Checklist post_numbers must refer to existing original posts.')
            covered = {number for item in plan['requirements'] for number in item['post_numbers']}
            if set(targets) - covered:
                raise ValueError(f'Checklist omitted explicitly requested posts: {sorted(set(targets) - covered)}.')
            for index, item in enumerate(plan['requirements'], 1):
                item['requirement_id'] = f'R{index}'
            return {**plan, 'feedback': state['human_feedback'], 'explicit_targets': targets,
                    'original_post_count': len(posts)}
        except (ValueError, OutputParserException) as error:
            correction = str(error)
            if attempt == 3:
                raise ValueError(f'Could not build a valid human revision checklist after 4 attempts: {error}') from error


def unchanged_requirements(before, after, plan):
    issues = []
    # An unchanged whole thread cannot satisfy an editing request, even if the
    # verifier says it did. Per-post checks apply only to explicit change requests.
    if (any(item['requires_change'] for item in plan['requirements']) and
            [p['text'].strip() for p in before] == [p['text'].strip() for p in after]):
        issues.append('The candidate thread is unchanged despite the human revision request.')
    for item in plan['requirements']:
        if not item['requires_change']:
            continue
        for number in item['post_numbers']:
            if number <= len(after) and before[number - 1]['text'].strip() == after[number - 1]['text'].strip():
                issues.append(f"{item['requirement_id']}: requested post {number} is unchanged: {item['request']}")
    # Targets explicitly named by the human must be represented in the fixed
    # checklist, including keep/preserve instructions (which need not change).
    covered = {number for item in plan['requirements'] for number in item['post_numbers']}
    for number in set(plan['explicit_targets']) - covered:
        issues.append(f'The fixed checklist omitted explicitly requested post {number}.')
    return issues


async def verify_human_revision(state, candidate, plan, model, config=None):
    before, after = state['thread_posts'], candidate['thread_posts']
    issues = unchanged_requirements(before, after, plan)
    changed = [index for index, post in enumerate(after, 1)
               if index > len(before) or post != before[index - 1]]
    sources = {chunk['chunk_id']: chunk for chunk in state['retrieved_chunks']}
    # Supply only each candidate post's actual citations. Other passages cannot
    # be used to excuse an unsupported attribution.
    evidence = [{'post_number': index, 'cited_chunk_ids': [
        chunk_id for chunk_id in after[index - 1]['chunk_ids'] if chunk_id in sources]}
        for index in changed]
    cited_passages = {chunk_id: sources[chunk_id]['chunk_text'] for item in evidence
                      for chunk_id in item['cited_chunk_ids']}
    reviewer = model.with_structured_output(RevisionVerification, method='json_schema')
    report = RevisionVerification.model_validate(await reviewer.ainvoke([
        SystemMessage(content=(BASE / 'prompts' / 'human_revision_verifier.txt').read_text(encoding='utf-8')),
        HumanMessage(content=json.dumps({'feedback': state['human_feedback'], 'checklist': plan,
            'before_posts': numbered(before), 'candidate_posts': numbered(after),
            'changed_post_numbers': changed, 'post_evidence': evidence, 'cited_passages': cited_passages,
            'deterministic_issues': issues}, ensure_ascii=False)),
    ], config=config)).model_dump()
    expected = {item['requirement_id'] for item in plan['requirements']}
    actual = [item['requirement_id'] for item in report['requirements']]
    if set(actual) != expected or len(actual) != len(expected):
        issues.append('Verifier must assess every checklist requirement exactly once, using its original ID.')
    for item in report['requirements']:
        if item['status'] != 'met':
            issues.append(f"{item['requirement_id']} {item['status']}: {item['explanation']}")
    checked = [item['post_number'] for item in report['post_checks']]
    if set(checked) != set(changed) or len(checked) != len(changed):
        issues.append('Verifier must check every changed/new post exactly once.')
    for item in report['post_checks']:
        number = item['post_number']
        if not item['supported']:
            issues.append(f"Post {number} unsupported: {item['explanation']}")
        if item['has_factual_claims'] and item['supported'] and not item['evidence']:
            issues.append(f'Post {number}: supported factual claims require quoted evidence.')
        for quote in item['evidence']:
            chunk_id = quote['chunk_id']
            passage = sources.get(chunk_id, {}).get('chunk_text', '')
            if (not 1 <= number <= len(after) or chunk_id not in after[number - 1]['chunk_ids']
                    or not quote['quote'].strip()
                    or ' '.join(quote['quote'].split()) not in ' '.join(passage.split())):
                issues.append(f'Post {number}: verifier quote for {chunk_id} does not match its cited passage.')
    return {**report, 'passed': not issues, 'issues': issues,
            'thread_sha256': hashlib.sha256(candidate['current_thread'].encode('utf-8')).hexdigest()}


def format_revision_verification(state):
    status = state.get('human_revision_status', 'not_run')
    lines = [f'Human revision verification: {status}']
    report = state.get('human_revision_verification') or {}
    for item in report.get('requirements', []):
        lines.append(f"{item['requirement_id']} [{item['status']}]: {item['explanation']}")
    lines.extend(f'Unresolved: {issue}' for issue in report.get('issues', []))
    if state.get('revision_error'):
        lines.append(f"Revision failed; previous draft retained: {state['revision_error']}")
    return '\n'.join(lines)
