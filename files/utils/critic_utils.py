"""Evidence-aware, advisory assessment of an entire generated X thread."""

import hashlib
import json
from pathlib import Path
import re
from typing import Annotated, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from utils.factuality_utils import audit_thread, apply_factuality_caps, factual_corrections

BASE = Path(__file__).resolve().parents[1]
CRITERIA = ('results_relevance', 'paper_methodology', 'thread_organization', 'clarity', 'engagement')


class CriterionScore(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    score: int = Field(strict=True, ge=1, le=10)
    reason: str = Field(min_length=1, max_length=1500)
    chunk_ids: list[str] = Field(max_length=20, description='Supporting supplied chunk IDs; empty if none apply.')


class ThreadCritique(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    results_relevance: CriterionScore
    paper_methodology: CriterionScore
    thread_organization: CriterionScore
    clarity: CriterionScore
    engagement: CriterionScore
    opening_effective: bool = Field(strict=True)
    opening_feedback: str = Field(min_length=1, max_length=800)
    closing_effective: bool = Field(strict=True)
    closing_feedback: str = Field(min_length=1, max_length=800)
    voice_effective: bool = Field(strict=True)
    voice_feedback: str = Field(min_length=1, max_length=800)
    suggested_revisions: list[Annotated[str, Field(min_length=1, max_length=600)]] = Field(max_length=8)
    critical_issues: list[Annotated[str, Field(min_length=1, max_length=600)]] = Field(max_length=8)
    evidence_limitations: str = Field(min_length=1, max_length=1500)
    needs_more_evidence: bool = Field(default=False, strict=True)
    evidence_queries: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(default_factory=list, max_length=3)
    catastrophic_failure: bool = Field(default=False, strict=True)
    catastrophic_reasons: list[Annotated[str, Field(min_length=1, max_length=600)]] = Field(default_factory=list, max_length=8)
    incomplete_posts: list[Annotated[int, Field(strict=True, ge=1, le=10)]] = Field(default_factory=list, max_length=10)


def critic_evidence(state):
    """Bound context and independently include main-paper section passages."""
    retrieved = state.get('retrieved_chunks', [])
    cited = {chunk_id for post in state.get('thread_posts', []) for chunk_id in post['chunk_ids']}
    prioritized = [chunk for chunk in retrieved if chunk['chunk_id'] in cited]
    prioritized += [chunk for chunk in retrieved if chunk['chunk_id'] not in cited]
    header = re.compile(r'^(?:Key Points|Abstract|Results|Conclusions(?: and Relevance)?|'
                        r'Main Outcomes and Measures|Methods|Limitations)\s*$', re.I | re.M)
    main = [chunk for chunk in state.get('chunks', []) if chunk['source_relevance'] == 'Main']
    sections = [chunk for chunk in main if header.search(chunk['chunk_text'])]
    # The first main chunks are a fallback for synthetic/custom papers without headings.
    sections = list({chunk['chunk_id']: chunk for chunk in main[:3] + sections}.values())[:8]

    def serialize(chunks):
        return [{**chunk, 'fp': str(chunk['fp'])} for chunk in chunks]

    return {'retrieved_evidence': serialize(prioritized[:12]),
            'main_paper_context': serialize(sections),
            'total_retrieved_chunks': len(retrieved), 'total_main_paper_chunks': len(main)}


async def assess_thread(state, model, model_name=None, *, manual_review=False):
    """Assess a draft, allowing at most three error-informed validation retries."""
    context = critic_evidence(state)
    posts = [{**post, 'post_number': index}
             for index, post in enumerate(state.get('thread_posts', []), 1)]
    valid_numbers = list(range(1, len(posts) + 1))
    known_ids = {chunk['chunk_id'] for key in ('retrieved_evidence', 'main_paper_context')
                 for chunk in context[key]}
    passages = list({c['chunk_id']: {'chunk_id': c['chunk_id'], 'chunk_text': c['chunk_text']}
                     for key in ('retrieved_evidence', 'main_paper_context') for c in context[key]}.values())
    if manual_review:
        from utils.factuality_utils import manual_review_audit
        audit = manual_review_audit(posts)
    else:
        audit = await audit_thread(posts, passages, model)
    findings = factual_corrections(audit)
    schema = critic_schema_for_evidence(known_ids, valid_numbers)
    assessment = model.with_structured_output(schema, method='json_schema')
    system = SystemMessage(content=(BASE / 'prompts' / 'thread_critic.txt').read_text(encoding='utf-8')
                           + '\n\n' + (BASE / 'prompts' / 'thread_style.txt').read_text(encoding='utf-8')
                           + ('\nManual-review protocol: return scores and actionable issues even if '
                              'unresolved. Independent verification is deferred; it did not pass or '
                              'identify a confirmed error. The draft will be left for manual revision.'
                              if manual_review else ''))
    correction = None
    validation_errors = []
    for attempt in range(1, 5):
        payload = {
            'task': state['task_prompt'], 'thread': state['current_thread'],
            'approved_writing_preferences': [{'category': p['category'], 'preference': p['preference']}
                                             for p in state.get('writing_preferences', [])],
            'posts': posts, 'post_count': len(posts), 'valid_post_numbers': valid_numbers, **context,
            'allowed_chunk_ids': sorted(known_ids),
            'verified_factual_corrections': findings,
            'validation_correction': correction,
            'thread_length': {'minimum': state.get('min_posts', 5), 'target': state.get('target_posts', 8),
                              'maximum': state.get('max_posts', 10)},
        }
        response = None
        try:
            response = await assessment.ainvoke([system, HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
        except (ValidationError, OutputParserException, json.JSONDecodeError) as error:
            # Only output parsing/validation failures are repairable here; connection
            # and provider failures must still propagate to the graph's error handler.
            failure = error
            response = getattr(error, 'llm_output', None)
        else:
            try:
                critique = ThreadCritique.model_validate(response)
                invalid = sorted(set(critique.incomplete_posts) - set(valid_numbers))
                if invalid:
                    raise ValueError(f'Critic identified incomplete posts {invalid} outside the supplied thread. '
                                     f'Valid post numbers are {valid_numbers}; use [] if none are incomplete.')
                for name in CRITERIA:
                    unknown = sorted(set(getattr(critique, name).chunk_ids) - known_ids)
                    if unknown:
                        raise ValueError(f'Critic cited chunk IDs {unknown} outside its supplied evidence in {name}.')
            except ValueError as error:
                failure = error
            else:
                break
        validation_errors.append(f'{type(failure).__name__}: {failure}')
        if attempt == 4:
            raise ValueError(f'Critic output invalid after 4 attempts (3 retries). {validation_errors[-1]}') from failure
        correction = {
            'error': validation_errors[-1],
            'previous_output': response.model_dump() if isinstance(response, BaseModel) else response,
            'valid_post_numbers': valid_numbers, 'allowed_chunk_ids': sorted(known_ids),
            'instruction': 'Return a complete corrected ThreadCritique. Reassess the actual supplied posts; '
                           'do not invent, renumber, or clamp post references, or remove a real concern merely '
                           'to pass validation. Use [] only when no supplied post is incomplete.',
        }
    uncapped = critique.model_dump()
    final, caps = apply_factuality_caps(uncapped, audit)
    for finding in findings:
        issue = f"Post {finding['post_number']}: {finding['claim']} — {finding['explanation']}"
        final['critical_issues'] = [*final['critical_issues'], issue]
        final['suggested_revisions'] = [*final['suggested_revisions'],
                                       f"Post {finding['post_number']}: {finding['required_action']}"]
        if finding['verdict'] == 'contradicted' and finding['severity'] == 'major':
            final['catastrophic_failure'] = True
            final['catastrophic_reasons'] = [*final['catastrophic_reasons'], issue]
    if findings:
        # Repair source-backed errors before pursuing unrelated editorial gaps.
        unresolved = [f for f in findings if not f['sentence_ids'] or f['verdict'] == 'insufficient_evidence']
        final['needs_more_evidence'] = bool(unresolved)
        final['evidence_queries'] = [f"Find evidence for: {f['claim']}" for f in unresolved[:3]]
    return {**final, 'factuality_audit': audit, 'factual_corrections': findings,
            'score_caps': caps, 'uncapped_scores': {name: uncapped[name] for name in CRITERIA},
            'assessment_attempts': attempt, 'validation_errors': validation_errors,
            'average_score': round(sum(final[name]['score'] for name in CRITERIA) / len(CRITERIA), 2),
            'thread_sha256': hashlib.sha256(state['current_thread'].encode('utf-8')).hexdigest(),
            'model': model_name or getattr(model, 'model_name', type(model).__name__),
            'rubric_version': '7-independent-result-claims',
            'supplied_retrieved_chunks': len(context['retrieved_evidence']),
            'supplied_main_chunks': len(context['main_paper_context']),
            **({'review_metadata': {'status': 'provisional', 'manual_review_required': True,
                                    'verification_policy': 'manual-review-one-pass-v1'}} if manual_review else {})}


def revision_feedback(report):
    """Keep the full audit in history; give the writer only actionable findings."""
    feedback = {k: v for k, v in report.items() if k not in ('factuality_audit', 'uncapped_scores')}
    findings = report.get('factual_corrections', [])
    feedback['factual_corrections'] = [{k: v for k, v in f.items() if k != 'source_quotes'} for f in findings]
    feedback['verified_source_sentences'] = list({q['sentence_id']: q for f in findings
                                                 for q in f['source_quotes']}.values())
    return feedback


def critic_schema_for_evidence(known_ids, post_numbers):
    """Restrict decoding; the original runtime membership checks remain mandatory."""
    allowed = tuple(sorted(known_ids))
    criterion = create_model('CriterionScore', __base__=CriterionScore,
        chunk_ids=(list[Literal[allowed]] if allowed else list[str],
                   Field(max_length=20 if allowed else 0)))
    numbers = tuple(post_numbers)
    return create_model('ThreadCritique', __base__=ThreadCritique,
        **{name: (criterion, ...) for name in CRITERIA},
        incomplete_posts=(list[Literal[numbers]] if numbers else list[int],
                          Field(default_factory=list, max_length=len(numbers))))


def format_critique(state):
    report = state.get('critic_review')
    if not report:
        return f"Critic: {state.get('critic_status', 'not_run')}" + (
            f" — {state['critic_error']}" if state.get('critic_error') else '')
    lines = ['=== Thread Critic ===']
    for name in CRITERIA:
        rating = report[name]
        lines.append(f"{name.replace('_', ' ').title()}: {rating['score']}/10 — {rating['reason']}")
    lines.append(f"Average: {report['average_score']}/10 (advisory, not an approval)")
    lines.append(f"Assessment attempts: {report.get('assessment_attempts', 1)}/4; "
                 f"validation retries: {len(report.get('validation_errors', []))}")
    for name in ('opening', 'closing', 'voice'):
        lines.append(f"{name.title()}: {'effective' if report.get(name + '_effective') else 'needs work'}"
                     f" — {report.get(name + '_feedback', 'Not assessed in this saved review.')}")
    lines.append(f"Automatic correction rounds: {state.get('critic_iteration', 0)}/"
                 f"{state.get('max_critic_iterations', 5)}; target average: "
                 f"{state.get('critic_target_score', 9.0)}; status: {state.get('critic_loop_status', 'unknown')}")
    if state.get('revision_error'):
        lines.append(f"Revision failed: {state['revision_error']}")
    if state.get('regeneration_error'):
        lines.append(f"Regeneration failed: {state['regeneration_error']}")
    lines.append(f"Last correction action: {state.get('critic_action', 'none')}; "
                 f"regeneration rounds: {state.get('regeneration_count', 0)}")
    lines += [f'Critical issue: {issue}' for issue in report['critical_issues']]
    lines += [f'Catastrophic issue: {issue}' for issue in report.get('catastrophic_reasons', [])]
    if report.get('incomplete_posts'):
        lines.append(f"Incomplete sentences in posts: {report['incomplete_posts']}")
    lines += [f'Suggested revision: {item}' for item in report['suggested_revisions']]
    lines.append(f"Evidence limitations: {report['evidence_limitations']}")
    return '\n'.join(lines)
