from typing_extensions import runtime

from langgraph.graph import START, END, StateGraph
from utils.document_utils import load_document, chunk_document, get_fps
from typing import TypedDict, Annotated, Any, Literal
from operator import add
from pathlib import Path
import argparse
import json
import logging
import hashlib
import math
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from tempfile import TemporaryDirectory
import sys
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.exceptions import OutputParserException
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.runtime import Runtime
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from utils.query_utils import DEFAULT_THREAD_TASK, create_query_model, make_query_node
from utils.mcp_utils import model_server_environment
from utils.critic_utils import assess_thread, format_critique, critic_evidence, revision_feedback
from utils.regeneration_utils import plan_fresh_thread, RegenerationPlan
from utils.post_utils import omit_decoding_length_limit, post_boundary_problems
from utils.length_repair_utils import repair_overlong_posts
from utils.thread_display import number_posts, format_thread_preview, format_post_evidence
from utils.revision_utils import build_revision_checklist, verify_human_revision, format_revision_verification
from utils.preference_utils import (DEFAULT_MEMORY_PATH, list_preferences, infer_preferences,
                                    confirm_preferences)

BASE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_PATH = BASE / 'axa_checkpoints.db'
MAX_REVISION_TOOL_RETRIES = 3
REGENERATE_BELOW_SCORE = 5.0

class source_cnt(TypedDict):
    main_idx : int
    supp_idx : int
    misc_idx : int

class metachunk(TypedDict):
    fp: Path
    document_name: str
    source_relevance: str
    chunk_id : str
    chunk_text: str

class retrieval(TypedDict):
    fps : Annotated[list[Path], add]
    chunks: Annotated[list[metachunk], add]
    retrieved_chunks: Annotated[list[metachunk], add]
    chunk_size: int
    overlap: int
    startidx: source_cnt
    task_prompt: str
    current_thread: str
    search_text: str
    query_reason: str
    draft_reason: str
    query_history: list[str]
    thread_posts: list[dict]
    iteration: int
    max_iterations: int
    complete: bool
    stop_reason: str
    human_feedback: str | None
    human_approved: bool | None
    review_decision: str
    revision_count: int
    max_revisions: int
    revision_error: str
    revision_tool_attempts: int
    critic_review: dict | None
    critic_status: str
    critic_error: str
    critic_iteration: int
    manual_review: bool
    max_critic_iterations: int
    critic_target_score: float
    critic_feedback: dict | None
    critic_loop_status: str
    critic_history: Annotated[list[dict], add]
    auto_refining: bool
    min_posts: int
    target_posts: int
    max_posts: int
    critic_action: str
    regeneration_count: int
    regeneration_plan: dict | None
    regeneration_error: str
    critic_source_ids: Annotated[list[str], add]
    draft_repair_attempts: int
    human_revision_plan: dict | None
    human_revision_verification: dict | None
    human_revision_status: str
    human_revision_history: Annotated[list[dict], add]
    writing_preferences: list[dict]
    preference_memory_path: str
    preference_memory_status: str
    preference_memory_error: str
    preference_proposals: list[dict]
    preference_decisions: list[dict]


@dataclass
class AXAContext:
    """Live dependencies live outside checkpointable graph state."""
    llm: Any = None
    search_tool: Any = None
    model_name: str | None = None
    keyword_only: bool = False
    search_mode: str | None = None
    k: int = 5
    stack: AsyncExitStack | None = None
    session_task: Any = None
    session_stop: Any = None
    review_enabled: bool = False
    critic_llm: Any = None
    critic_model_name: str | None = None
    critic_enabled: bool = True
    memory_enabled: bool = True
    memory_path: Path | None = None
    review_handler: Any = None
    preference_handler: Any = None
    mcp_environment: dict | None = None


class ThreadPost(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    text: str = Field(min_length=1, max_length=280,
                      description='A complete readable post. Aim for 160–240 characters; validation rejects more than 280.',
                      json_schema_extra=omit_decoding_length_limit)
    chunk_ids: list[str] = Field(min_length=1,
                                description='Evidence chunk IDs supporting the claims in this post.')


class ThreadDraft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    posts: list[ThreadPost] = Field(min_length=1, max_length=10)
    complete: bool = Field(description='Whether the task is covered using the available evidence.')
    reason: str = Field(min_length=1, max_length=500,
                        description='Briefly explain completion or the evidence still missing.')


def draft_schema_for_evidence(evidence, *, allow_overlong=False):
    """Constrain model decoding to this invocation's exact evidence IDs.

    Runtime membership validation below remains mandatory for providers that do
    not enforce JSON Schema, injected clients, and checkpointed/tool responses.
    """
    allowed = tuple(sorted({chunk['chunk_id'] for chunk in evidence}))
    if not allowed:
        raise ValueError('Cannot build a cited draft schema without evidence.')
    citation_type = Literal[allowed]
    fields = {'chunk_ids': (list[citation_type], Field(min_length=1,
                           description='Exact IDs from supplied evidence supporting this post.'))}
    if allow_overlong:
        # Parse rejected long bodies intact so targeted correction can see them.
        # The accepted output is still validated with the strict ThreadDraft below.
        fields['text'] = (str, Field(min_length=1,
                            description='Complete post body; aim for 160–240 characters.'))
    cited_post = create_model('ThreadPost', __base__=ThreadPost, **fields)
    return create_model('ThreadDraft', __base__=ThreadDraft,
                        posts=(list[cited_post], Field(min_length=1, max_length=10)))


class DraftValidationError(ValueError):
    """An output defect that can be described to the model on the next attempt."""

    def __init__(self, message, *, issues, previous_output=None):
        super().__init__(message)
        self.correction = {'issues': issues, 'previous_output': previous_output}
        logging.getLogger('AXA.validation').warning(
            message, extra={'validation_details': self.correction})


def draft_output_error(error, previous_output=None):
    if isinstance(error, ValidationError):
        issues = [{'field': '.'.join(map(str, item['loc'])),
                   'problem': item['msg'], 'type': item['type'],
                   'rejected_input': item.get('input'),
                   **({'rejected_text': item['input']} if isinstance(item.get('input'), str) else {})}
                  for item in error.errors(include_url=False)]
    else:
        issues = [{'field': 'output', 'problem': 'Return valid JSON matching the required ThreadDraft schema.'}]
        if previous_output is None:
            previous_output = getattr(error, 'llm_output', None)
    detail = '; '.join(f"{item['field']}: {item['problem']}" for item in issues)
    return DraftValidationError('Generated thread output failed validation. ' + detail, issues=issues,
                                previous_output=previous_output)

# Lang Graph Functions
def get_fps_lg(state: retrieval):
    # Explicit paths allow noninteractive runs and avoid appending paths twice.
    return {} if state.get('fps') else {'fps': get_fps()}

def chunk_documents_lg(state : retrieval):
    fps = state['fps']
    chunk_size = state['chunk_size']
    overlap = state['overlap']
    wrapped_chunks = []
    counter = state['startidx'].copy()
    for fp in fps:

        # Load the Document Content
        document_content = load_document(fp)

        # Determine the Source Relevance & Indexing
        if "paper" in Path(fp).parts:
            source_relevance = "Main"
            startidx = counter['main_idx']
        elif "supplementary" in Path(fp).parts:
            source_relevance = "Supplementary"
            startidx = counter['supp_idx']
        else:
            source_relevance = "Miscellaneous"
            startidx = counter['misc_idx']

        # Chunk the Document
        chunks = chunk_document(document_content, chunk_size, overlap, source_relevance, startidx)

        # Wrap the chunks with metadata
        wrapped_chunks.extend([
            {
                "fp": fp,
                "document_name": fp.stem,
                "source_relevance": source_relevance,
                "chunk_id": chunk.split(":", 1)[0].strip("[]"),
                "chunk_text": chunk.split(":", 1)[1].strip()
            }
            for chunk in chunks
        ])

        # Update the start index for the next document
        if source_relevance == "Main":
            counter['main_idx'] += len(chunks)
        elif source_relevance == "Supplementary":
            counter['supp_idx'] += len(chunks)
        else:
            counter['misc_idx'] += len(chunks)

    return {'chunks': wrapped_chunks, 'startidx': counter}

def export_chunks(chunks, output_path):
    """Write the selected paper's chunk snapshot for the MCP server."""
    if not chunks:
        raise ValueError('No chunks to export.')
    if len({chunk['chunk_id'] for chunk in chunks}) != len(chunks):
        raise ValueError('Chunk IDs must be unique before export.')
    records = [{**chunk, 'fp': str(chunk['fp'])} for chunk in chunks]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')


def init_llm(state: retrieval, runtime: Runtime[AXAContext]):
    """Validate and initialize state for a new run; the wrapper creates the model."""
    max_iterations = state.get('max_iterations', 3)
    if type(max_iterations) is not int or not 1 <= max_iterations <= 20:
        raise ValueError('max_iterations must be an integer between 1 and 20.')
    if type(runtime.context.k) is not int or not 1 <= runtime.context.k <= 20:
        raise ValueError('k must be an integer between 1 and 20.')
    max_revisions = state.get('max_revisions', 3)
    if type(max_revisions) is not int or not 0 <= max_revisions <= 20:
        raise ValueError('max_revisions must be an integer between 0 and 20.')
    max_critic_iterations = state.get('max_critic_iterations', 5)
    if type(max_critic_iterations) is not int or not 0 <= max_critic_iterations <= 20:
        raise ValueError('max_critic_iterations must be an integer between 0 and 20.')
    manual_review = state.get('manual_review', False)
    if type(manual_review) is not bool:
        raise ValueError('manual_review must be a boolean.')
    if manual_review:
        max_critic_iterations = 0
    target_score = state.get('critic_target_score', 9.0)
    if type(target_score) not in (int, float) or not math.isfinite(target_score) or not 1 <= target_score <= 10:
        raise ValueError('critic_target_score must be a finite number between 1 and 10.')
    min_posts, target_posts, max_posts = (state.get('min_posts', 5), state.get('target_posts', 8), state.get('max_posts', 10))
    if any(type(value) is not int for value in (min_posts, target_posts, max_posts)) or not 1 <= min_posts <= target_posts <= max_posts <= 10:
        raise ValueError('Require 1 <= min_posts <= target_posts <= max_posts <= 10.')
    preferences, memory_error = [], ''
    memory_path = runtime.context.memory_path or DEFAULT_MEMORY_PATH
    if runtime.context.memory_enabled:
        try:
            preferences = list_preferences(memory_path, limit=20)
        except Exception as error:
            memory_error = f'Could not load writing preferences: {error}'
            print(memory_error, file=sys.stderr)
    return {
        'task_prompt': state.get('task_prompt', DEFAULT_THREAD_TASK),
        'current_thread': state.get('current_thread', ''),
        'query_history': state.get('query_history', []),
        'thread_posts': state.get('thread_posts', []),
        'iteration': 0, 'max_iterations': max_iterations,
        'complete': False, 'stop_reason': '',
        'human_feedback': None,
        'human_approved': None, 'review_decision': '',
        'revision_count': 0, 'max_revisions': max_revisions, 'revision_error': '',
        'revision_tool_attempts': 0,
        'critic_review': None, 'critic_status': 'not_run', 'critic_error': '',
        'critic_iteration': 0, 'max_critic_iterations': max_critic_iterations,
        'manual_review': manual_review,
        'critic_target_score': target_score, 'critic_feedback': None,
        'critic_loop_status': 'not_run', 'critic_history': [], 'auto_refining': False,
        'critic_action': 'none', 'regeneration_count': 0, 'regeneration_plan': None, 'regeneration_error': '',
        'critic_source_ids': [],
        'draft_repair_attempts': 0,
        'human_revision_plan': None, 'human_revision_verification': None,
        'human_revision_status': 'not_run', 'human_revision_history': [],
        'writing_preferences': preferences, 'preference_memory_path': str(Path(memory_path).resolve()),
        'preference_memory_status': 'disabled' if not runtime.context.memory_enabled else 'error' if memory_error else 'loaded',
        'preference_memory_error': memory_error, 'preference_proposals': [], 'preference_decisions': [],
        'min_posts': min_posts, 'target_posts': target_posts, 'max_posts': max_posts,
        'draft_reason': '',
    }


async def gen_query(state: retrieval, runtime: Runtime[AXAContext]):
    """Choose one next search from the task, current draft, and evidence gaps."""
    search_limit = state['max_iterations'] + (state.get('max_critic_iterations', 5) if state.get('auto_refining') else 0)
    if state['iteration'] >= search_limit:
        raise ValueError('Retrieval iteration limit reached.')
    query_node = make_query_node(runtime.context.llm)
    update = await query_node({
        'task_prompt': state['task_prompt'],
        'current_thread': '' if state.get('auto_refining') and state.get('critic_action') == 'regenerate'
                           else state['current_thread'],
        'query_history': state['query_history'],
        'evidence': state.get('retrieved_chunks', []),
        'draft_reason': state.get('draft_reason', ''),
        'critic_feedback': state.get('critic_feedback'),
        'thread_length': {'minimum': state.get('min_posts', 5), 'target': state.get('target_posts', 8),
                          'maximum': state.get('max_posts', 10)},
    })
    return {**update, 'iteration': state['iteration'] + 1,
            'query_history': [*state['query_history'], update['search_text']]}


async def retrieve_chunks(state: retrieval, runtime: Runtime[AXAContext]):
    """Search through MCP, starting one server/index for the entire run."""
    context = runtime.context
    if context.search_tool is None:
        if context.stack is None:
            raise ValueError('Use run_axa() to manage the MCP session, or inject a search_tool.')
        folder = context.stack.enter_context(TemporaryDirectory(prefix='.axa-run-', dir=BASE))
        snapshot = Path(folder) / 'chunks.json'
        export_chunks(state['chunks'], snapshot)
        args = [str(BASE / 'retrieval_server.py'), '--chunks', str(snapshot)]
        if context.keyword_only:
            args.append('--keyword-only')
        client = MultiServerMCPClient({'papers': {
            'command': sys.executable, 'args': args, 'transport': 'stdio',
            'env': context.mcp_environment if context.mcp_environment is not None else model_server_environment(),
        }})
        ready = asyncio.get_running_loop().create_future()
        context.session_stop = asyncio.Event()
        context.session_task = asyncio.create_task(_hold_mcp_session(client, context.session_stop, ready))
        context.search_tool = await ready
    arguments = {'query_text': state['search_text'], 'k': context.k}
    if context.search_mode:
        arguments['mode'] = context.search_mode
    result = await context.search_tool.ainvoke(arguments)
    blocks = [result] if isinstance(result, str) else result
    candidates = []
    for block in blocks:
        payload = json.loads(block if isinstance(block, str) else block['text'])
        candidates.extend(payload if isinstance(payload, list) else [payload])
    indexed = {chunk['chunk_id']: chunk for chunk in state['chunks']}
    seen = {chunk['chunk_id'] for chunk in state.get('retrieved_chunks', [])}
    new_chunks = []
    for candidate in candidates:
        chunk_id = candidate['chunk_id']
        if chunk_id not in indexed:
            raise ValueError(f'MCP returned an unknown source chunk: {chunk_id}')
        if chunk_id not in seen:
            # Use the canonical local snapshot so IDs and source text stay aligned.
            new_chunks.append(indexed[chunk_id])
            seen.add(chunk_id)
    return {'retrieved_chunks': new_chunks}


async def _hold_mcp_session(client, stop, ready):
    """Enter and exit the AnyIO MCP session in the same owning asyncio task.

    LangGraph runs different nodes in separate tasks, so a node cannot enter a
    persistent session and leave its context manager for a later node to exit.
    """
    try:
        async with client.session('papers') as session:
            tools = await load_mcp_tools(session, handle_tool_errors=False)
            ready.set_result(next(tool for tool in tools if tool.name == 'search_paper'))
            await stop.wait()
    except BaseException as error:
        if not ready.done():
            ready.set_exception(error)
        else:
            raise


async def gen_thread(state: retrieval, runtime: Runtime[AXAContext]):
    """Revise the draft using accumulated evidence and return completion status."""
    state = writing_memory_state(state, runtime)
    correction = None
    for attempt in range(MAX_REVISION_TOOL_RETRIES + 1):
        try:
            update = await generate_draft(state, runtime.context.llm, correction=correction)
            return {**update, 'draft_repair_attempts': attempt}
        except DraftValidationError as error:
            if attempt == MAX_REVISION_TOOL_RETRIES:
                raise
            correction = make_draft_correction(error, state, require_minimum=False)


def make_draft_correction(error, state, *, require_minimum=True):
    schema = draft_schema_for_evidence(state['retrieved_chunks']).model_json_schema()
    enforce_minimum = require_minimum or len(state.get('thread_posts', [])) >= state.get('min_posts', 5)
    schema['properties']['posts']['minItems'] = state.get('min_posts', 5) if enforce_minimum else 1
    schema['properties']['posts']['maxItems'] = state.get('max_posts', 10)
    return {**error.correction,
            'allowed_chunk_ids': sorted(chunk['chunk_id'] for chunk in state['retrieved_chunks']),
            'required_schema': schema,
            'writing_limits': {'maximum_characters_per_post': 280, 'target_characters_per_post': '160–240',
                               'numbering_added_after_generation': True,
                               'safe_body_character_budget': 280 - len(f"[{state.get('max_posts', 10)}/{state.get('max_posts', 10)}] "),
                               'instruction': 'Rewrite complete thoughts; never truncate text or just append punctuation to a fragment.'}}


async def generate_draft(state: retrieval, llm, *, correction=None, fresh=False, require_minimum=False):
    """Generate and validate a complete replacement draft against known evidence."""
    evidence = state.get('retrieved_chunks', [])
    if not evidence:
        return {'complete': False, 'stop_reason': 'no_evidence'}
    writer = llm.with_structured_output(draft_schema_for_evidence(evidence, allow_overlong=True), method='json_schema')
    messages = [
        SystemMessage(content=(BASE / 'prompts' / 'thread_generator.txt').read_text(encoding='utf-8')
                      + '\n\n' + (BASE / 'prompts' / 'thread_style.txt').read_text(encoding='utf-8')),
        HumanMessage(content=json.dumps({
            'task': state['task_prompt'], 'current_draft_thread': '' if fresh else state['current_thread'],
            'generation_mode': 'regenerate' if fresh else 'revise' if state['current_thread'] else 'initial',
            'fresh_outline': state.get('regeneration_plan') if fresh else None,
            'current_posts': [] if fresh else [{'post_number': index, 'text': post['text'],
                                               'chunk_ids': post.get('chunk_ids', [])}
                                               for index, post in enumerate(state.get('thread_posts', []), 1)],
            'allowed_chunk_ids': sorted({chunk['chunk_id'] for chunk in evidence}),
            'human_feedback': state['human_feedback'],
            'revision_correction': correction,
            'critic_feedback': state.get('critic_feedback'),
            'revision_request': state.get('revision_request'),
            'human_revision_checklist': state.get('human_revision_plan'),
            'approved_writing_preferences': [{'category': item['category'], 'preference': item['preference']}
                                             for item in state.get('writing_preferences', [])],
            'thread_length': {'minimum': state.get('min_posts', 5), 'target': state.get('target_posts', 8),
                              'maximum': state.get('max_posts', 10),
                              'minimum_required_for_this_output': require_minimum or
                                  len(state.get('thread_posts', [])) >= state.get('min_posts', 5)},
            'post_format': {'numbering_added_after_generation': True, 'final_character_limit': 280,
                            'safe_body_character_budget': 280 - len(f"[{state.get('max_posts', 10)}/{state.get('max_posts', 10)}] ")},
            'evidence': [{**chunk, 'fp': str(chunk['fp'])} for chunk in evidence],
        }, ensure_ascii=False)),
    ]
    try:
        output = await writer.ainvoke(messages)
    except (ValidationError, OutputParserException, json.JSONDecodeError) as error:
        raw = getattr(error, 'llm_output', None)
        try:
            # Structured parsers preserve full JSON when the failure is a post's
            # runtime length limit. Recover it only to attempt validated repair.
            output = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            output = None
        if not isinstance(output, dict) or not isinstance(output.get('posts'), list) or not any(
                isinstance(p, dict) and isinstance(p.get('text'), str) and len(p['text']) > 280
                for p in output.get('posts', [])):
            raise draft_output_error(error, raw) from error
    try:
        output = await repair_overlong_posts(output, evidence, llm)
    except (ValueError, OutputParserException) as error:
        rejected = output.model_dump() if isinstance(output, BaseModel) else output
        issues = [{'field': f'posts.{i}.text',
                   'problem': f'Post {i + 1} has {p["character_count"]} characters including its '
                              f'prefix; final limit is 280 and body limit is {p["body_character_limit"]}. '
                              f'Targeted length correction failed: {error}',
                   'rejected_text': rejected['posts'][i]['text']}
                  for i, p in enumerate(number_posts(rejected['posts'])) if not p['within_limit']]
        raise DraftValidationError(' '.join(issue['problem'] for issue in issues),
                                   issues=issues, previous_output=rejected) from error
    try:
        draft = ThreadDraft.model_validate(output)
    except ValidationError as error:
        raise draft_output_error(error, output) from error
    known_ids = {chunk['chunk_id'] for chunk in evidence}
    issues = []
    minimum = state.get('min_posts', 5)
    if (require_minimum or len(state.get('thread_posts', [])) >= minimum) and len(draft.posts) < minimum:
        issues.append({'field': 'posts',
                       'problem': f'Return at least {minimum} substantive posts (target {state.get("target_posts", 8)}); '
                                  f'{len(draft.posts)} posts cannot replace the existing thread. '
                                  'Return the whole thread, not only changed posts. Do not fabricate missing facts.',
                       'actual_count': len(draft.posts), 'minimum_count': minimum})
    if len(draft.posts) > state.get('max_posts', 10):
        issues.append({'field': 'posts', 'problem': f"Use no more than {state['max_posts']} posts."})
    formatted = number_posts([post.model_dump() for post in draft.posts])
    for index, post in enumerate(draft.posts):
        if not formatted[index]['within_limit']:
            issues.append({'field': f'posts.{index}.text',
                           'problem': f"Post {index + 1} has {formatted[index]['character_count']} characters including "
                                      f"its [{index + 1}/{len(draft.posts)}] prefix; shorten its body to at most "
                                      f"{formatted[index]['body_character_limit']} characters without truncating a sentence.",
                           'rejected_text': post.text})
        for problem in post_boundary_problems(post.text):
            issues.append({'field': f'posts.{index}.text', 'problem': problem,
                           'rejected_text': post.text})
        unknown_ids = set(post.chunk_ids) - known_ids
        if unknown_ids:
            issues.append({'field': f'posts.{index}.chunk_ids',
                           'problem': f'Post {index + 1} cited chunk IDs {sorted(unknown_ids)} that were not retrieved. '
                                      'Use only allowed_chunk_ids whose supplied passages support this post; '
                                      'rewrite unsupported claims rather than substituting an arbitrary ID.',
                           'invalid_ids': sorted(unknown_ids)})
    if issues:
        raise DraftValidationError('Generated thread output failed validation. ' + ' '.join(issue['problem'] for issue in issues),
                                   issues=issues, previous_output=draft.model_dump())
    complete = draft.complete and len(draft.posts) >= state.get('min_posts', 5)
    reason = draft.reason if len(draft.posts) >= state.get('min_posts', 5) else (
        f"Need at least {state.get('min_posts', 5)} substantive posts; target {state.get('target_posts', 8)}. "
        'Retrieve missing evidence rather than padding. ' + draft.reason)
    stop_reason = 'complete' if complete else (
        'iteration_limit' if state['iteration'] >= state['max_iterations'] else 'needs_evidence'
    )
    return {'current_thread': '\n\n'.join(post.text for post in draft.posts),
            'thread_posts': [post.model_dump() for post in draft.posts],
            'complete': complete, 'stop_reason': stop_reason,
            'draft_reason': reason,
            'critic_review': None, 'critic_status': 'not_run', 'critic_error': '', 'regeneration_error': ''}


async def critique_thread(state: retrieval, runtime: Runtime[AXAContext]):
    """Score the terminal draft (and each successful revision) without approving it."""
    state = writing_memory_state(state, runtime)
    if not runtime.context.critic_enabled:
        return {'critic_review': None, 'critic_status': 'disabled', 'critic_error': '',
                'critic_loop_status': 'disabled', 'critic_feedback': None, 'auto_refining': False}
    if not state.get('current_thread'):
        return {'critic_review': None, 'critic_status': 'no_draft', 'critic_error': '',
                'critic_loop_status': 'no_draft', 'critic_feedback': None, 'auto_refining': False}
    try:
        report = await assess_thread(state, runtime.context.critic_llm,
                                     runtime.context.critic_model_name,
                                     **({'manual_review': True} if state.get('manual_review') else {}))
        length_ok = state.get('min_posts', 5) <= len(state.get('thread_posts', [])) <= state.get('max_posts', 10)
        accepted = (report['average_score'] >= state.get('critic_target_score', 9.0)
                    and report['average_score'] >= REGENERATE_BELOW_SCORE
                    and length_ok and not report['critical_issues'] and not report.get('needs_more_evidence')
                    and not report.get('catastrophic_failure') and not report.get('catastrophic_reasons')
                    and report['opening_effective'] and report['closing_effective'] and report['voice_effective']
                    and not report.get('incomplete_posts'))
        human_verified = (state.get('human_revision_status') == 'verified' and
                          (state.get('human_revision_verification') or {}).get('thread_sha256') ==
                          hashlib.sha256(state['current_thread'].encode('utf-8')).hexdigest())
        status = 'manual_review' if state.get('manual_review') else 'target_met' if accepted else 'human_review' if human_verified else (
            'iteration_limit' if state.get('critic_iteration', 0) >= state.get('max_critic_iterations', 5)
            else 'needs_correction')
        return {'critic_review': report, 'critic_status': 'scored', 'critic_error': '',
                'critic_loop_status': status, 'critic_feedback': revision_feedback(report), 'auto_refining': False,
                'critic_history': [{'correction_round': state.get('critic_iteration', 0), 'review': report,
                                    'thread': state['current_thread'], 'posts': state.get('thread_posts', []),
                                    'preceding_action': state.get('critic_action', 'none')}]}
    except Exception as error:
        # A failed critic must not destroy the draft or masquerade as a score.
        return {'critic_review': None, 'critic_status': 'error',
                'critic_error': f'{type(error).__name__}: {error}',
                'critic_loop_status': 'critic_error', 'critic_feedback': None, 'auto_refining': False}


def prepare_critic_revision(state: retrieval):
    """Persist the bounded correction counter before invoking tools or searches."""
    report = state['critic_review']
    regenerate = (report['average_score'] < REGENERATE_BELOW_SCORE
                  or report.get('catastrophic_failure') or report.get('catastrophic_reasons'))
    # The critic can inspect main-paper passages the writer has not yet received.
    # Transfer those exact canonical passages, never just the critic's claims/IDs.
    indexed = {chunk['chunk_id']: chunk for chunk in state.get('chunks', [])}
    seen = {chunk['chunk_id'] for chunk in state.get('retrieved_chunks', [])}
    added = [indexed[chunk['chunk_id']] for chunk in critic_evidence(state)['main_paper_context']
             if chunk['chunk_id'] in indexed and chunk['chunk_id'] not in seen]
    return {'critic_iteration': state.get('critic_iteration', 0) + 1,
            'critic_feedback': revision_feedback(report), 'auto_refining': True,
            'critic_action': 'regenerate' if regenerate else 'revise',
            'regeneration_count': state.get('regeneration_count', 0) + int(bool(regenerate)),
            'regeneration_plan': None, 'regeneration_error': '',
            'retrieved_chunks': added, 'critic_source_ids': [chunk['chunk_id'] for chunk in added]}


def route_after_critic(state: retrieval):
    return 'correct' if state.get('critic_loop_status') == 'needs_correction' else 'review'


def route_critic_correction(state: retrieval):
    if state['critic_feedback'].get('needs_more_evidence'):
        return 'search'
    return 'regenerate' if state.get('critic_action') == 'regenerate' else 'revise'


def route_after_retrieval(state: retrieval):
    if not state.get('auto_refining'):
        return 'generate'
    return 'regenerate' if state.get('critic_action') == 'regenerate' else 'revise'


async def plan_regeneration(state: retrieval, runtime: Runtime[AXAContext]):
    """Checkpoint a new outline before attempting a replacement draft."""
    state = writing_memory_state(state, runtime)
    correction = None
    for attempt in range(1, MAX_REVISION_TOOL_RETRIES + 2):
        try:
            plan = await plan_fresh_thread(state, runtime.context.llm, correction)
            return {'regeneration_plan': plan, 'regeneration_error': ''}
        except Exception as error:
            if attempt == MAX_REVISION_TOOL_RETRIES + 1:
                return {'regeneration_error': f'{type(error).__name__}: {error}',
                        'critic_loop_status': 'regeneration_error', 'auto_refining': False}
            if isinstance(error, (ValueError, OutputParserException)):
                correction = {'error': str(error), 'required_schema': RegenerationPlan.model_json_schema(),
                              'allowed_chunk_ids': [chunk['chunk_id'] for chunk in state['retrieved_chunks']]}


def route_after_regeneration_plan(state: retrieval):
    return 'review' if state.get('regeneration_error') else 'generate'


def make_regeneration_tool(state: retrieval, llm):
    @tool
    async def regenerate_thread(feedback: str, correction: dict | None = None) -> dict:
        """Generate a fresh complete thread from the saved outline and evidence, omitting the rejected draft."""
        if not feedback.strip() or not state.get('regeneration_plan') or not state.get('retrieved_chunks'):
            raise ValueError('Regeneration requires instructions, a fresh outline, and retrieved evidence.')
        return await generate_draft({**state, 'revision_request': feedback.strip()}, llm,
                                    correction=correction, fresh=True, require_minimum=True)
    return regenerate_thread


async def auto_regenerate_thread(state: retrieval, runtime: Runtime[AXAContext], config: RunnableConfig):
    update = await invoke_revision_tool(state, runtime, config,
        'Write a completely fresh thread from fresh_outline and verified evidence. '
        'Correct the critic diagnosis, preserve the task and human preferences, and do not recreate the rejected draft.',
        automatic=True, regenerate=True)
    if update.get('revision_error'):
        return {**update, 'regeneration_error': update['revision_error'],
                'critic_loop_status': 'regeneration_error', 'auto_refining': False}
    return {**update, 'regeneration_error': ''}


async def auto_revise_thread(state: retrieval, runtime: Runtime[AXAContext], config: RunnableConfig):
    feedback = ('Address the supplied critic_feedback and its evidence gaps and recommendations. '
                f"Write {state.get('min_posts', 5)}–{state.get('max_posts', 10)} substantive posts, "
                f"aiming for {state.get('target_posts', 8)}. Do not pad or invent facts.")
    update = await invoke_revision_tool(state, runtime, config, feedback, automatic=True)
    if update.get('revision_error'):
        return {**update, 'critic_loop_status': 'revision_error', 'auto_refining': False}
    return update


def route_after_auto_revision(state: retrieval):
    return 'review' if state.get('critic_loop_status') in ('revision_error', 'regeneration_error') else 'critic'


def route_after_thread(state: retrieval):
    if state['complete'] or state['stop_reason'] == 'no_evidence':
        return 'complete'
    return 'complete' if state['iteration'] >= state['max_iterations'] else 'incomplete'


async def run_axa(initial_state, *, llm=None, model_name=None, keyword_only=False,
                  mode=None, k=5, search_tool=None, review=False, callbacks=None,
                  thread_id=None, checkpoint_path=None, critic_llm=None,
                  critic_model_name=None, critic_enabled=True, memory_enabled=True, memory_path=None,
                  critic_timeout=1200, review_handler=None, mcp_environment=None, preference_handler=None):
    """Start or resume a SQLite-backed thread with fresh live dependencies.

    Pass None and an existing thread_id to resume without reapplying input state.
    Each invocation owns its database connection, including across event loops.
    """
    if thread_id is None:
        if initial_state is None:
            raise ValueError('A thread_id is required when resuming without initial_state.')
        thread_id = f'axa-{uuid4()}'
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError('thread_id must be a nonempty string.')
    database = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
    database.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(database)))
        graph = axa_graph.compile(checkpointer=checkpointer)
        config = {'callbacks': callbacks or [], 'configurable': {'thread_id': thread_id}}
        checkpoint = await checkpointer.aget_tuple(config)
        if checkpoint is None and initial_state is None:
            raise ValueError(f'No saved checkpoint exists for thread_id: {thread_id}')
        if checkpoint is not None:
            snapshot = await graph.aget_state(config)
            if not snapshot.next:
                print(f'Thread already finished: {thread_id}')
                return snapshot.values
            limits = snapshot.values
        else:
            limits = initial_state
        config['recursion_limit'] = (3 * limits.get('max_iterations', 3)
                                     + 4 * limits.get('max_revisions', 3)
                                     + 6 * limits.get('max_critic_iterations', 5) + 25)

        if llm is None:
            load_dotenv(BASE / '.env')
            llm = create_query_model(model_name)
        if critic_enabled and critic_llm is None:
            from utils.query_utils import critic_client
            if critic_model_name:
                load_dotenv(BASE / '.env')
                critic_llm = critic_client(create_query_model(critic_model_name), critic_timeout)
            else:
                critic_llm = critic_client(llm, critic_timeout)

        context = AXAContext(llm=llm, model_name=model_name, keyword_only=keyword_only,
                             search_mode=mode, k=k, search_tool=search_tool, stack=stack,
                             review_enabled=review, critic_llm=critic_llm,
                             critic_model_name=critic_model_name, critic_enabled=critic_enabled,
                             memory_enabled=memory_enabled, memory_path=Path(memory_path) if memory_path else None,
                             review_handler=review_handler, mcp_environment=mcp_environment,
                             preference_handler=preference_handler)
        try:
            print(f'{"Resuming" if checkpoint is not None else "Starting new"} thread: {thread_id}')
            return await graph.ainvoke(None if checkpoint is not None else initial_state,
                                       context=context, config=config, durability='sync')
        finally:
            if context.session_task is not None:
                context.session_stop.set()
                await context.session_task

def human_review(state: retrieval, runtime: Runtime[AXAContext]):
    """Print the current draft and evidence for human review."""
    if not runtime.context.review_enabled or not state.get('current_thread'):
        return {'review_decision': 'skip'}
    report = state.get('critic_review')
    print(f"\nDraft status: {state['stop_reason']}; critic: "
              f"{str(report['average_score']) + '/10' if report else state.get('critic_status', 'not run')}; "
              f"quality: {state.get('critic_loop_status', 'not run')}")
    print(format_thread_preview(state), flush=True)
    if state.get('human_revision_status', 'not_run') != 'not_run':
        print(format_revision_verification(state), flush=True)
    while True:
        try:
            approval = input('[Y] Accept  [N] Revise  [C] Cancel  [V] View Thread  [S] Critic details  '
                             '[E] Evidence (E3 for post 3): ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            approval = 'c'
        if approval in ('y', 'yes'):
            return {'human_approved': True, 'review_decision': 'approve',
                    'stop_reason': 'human_approved'}
        if approval in ('c', 'cancel'):
            return {'human_approved': False, 'review_decision': 'cancel',
                    'stop_reason': 'human_cancelled'}
        if approval in ('n', 'no'):
            if state['revision_count'] >= state['max_revisions']:
                return {'human_approved': False, 'review_decision': 'cancel',
                        'stop_reason': 'revision_limit'}
            return {'human_approved': False, 'review_decision': 'revise'}
        if approval == 'v':
            print(format_thread_preview(state), flush=True)
            continue
        if approval == 's':
            print(format_critique(state), flush=True)
            print(format_revision_verification(state), flush=True)
            continue
        if approval == 'e' or approval.startswith('e') and approval[1:].isdigit():
            print(format_post_evidence(state, int(approval[1:]) if approval != 'e' else None), flush=True)
            continue
        print('Enter Y, N, C, V, S, E, or E followed by a post number.')


def human_revision(state: retrieval):
    """Collect reviewer instructions; revision is a separate tool invocation."""
    print('\nREVISION FEEDBACK - refer to the post numbers below.')
    print(format_thread_preview(state), flush=True)
    while True:
        try:
            feedback = input('What should change? For example: "Rewrite post 3 and strengthen the closing." '
                             '(C to cancel): ').strip()
        except (EOFError, KeyboardInterrupt):
            feedback = 'c'
        if feedback.lower() in ('c', 'cancel'):
            return {'review_decision': 'cancel', 'stop_reason': 'human_cancelled'}
        if feedback:
            return {'human_feedback': feedback}
        print('Please enter feedback, or C to cancel.')


async def dispatch_human_review(state: retrieval, runtime: Runtime[AXAContext]):
    """Allow an asynchronous UI to review the same checkpointed graph."""
    if runtime.context.review_enabled and runtime.context.review_handler is not None:
        return await runtime.context.review_handler(state)
    return human_review(state, runtime)


def dispatch_human_revision(state: retrieval, runtime: Runtime[AXAContext]):
    if runtime.context.review_handler is not None:
        feedback = state.get('human_feedback', '')
        if not isinstance(feedback, str) or not feedback.strip():
            raise ValueError('The review interface must supply revision feedback.')
        return {'human_feedback': feedback.strip()}
    return human_revision(state)


def make_revision_tool(state: retrieval, llm, *, automatic=False):
    """Bind the trusted draft and evidence for revision and output correction."""
    @tool
    async def revise_thread(feedback: str, correction: dict | None = None) -> dict:
        """Revise the current thread using reviewer feedback and retrieved evidence.

        Return validated posts and source references. Cannot publish or fetch evidence.
        """
        if not feedback.strip():
            raise ValueError('Revision feedback must not be empty.')
        if not state.get('current_thread') or not state.get('retrieved_chunks'):
            raise ValueError('Revision requires a draft and supporting evidence.')
        return await generate_draft({**state,
                                     'human_feedback': state.get('human_feedback') if automatic else feedback.strip(),
                                     'revision_request': feedback.strip()}, llm,
                                    correction=correction, require_minimum=True)
    return revise_thread


async def revise_thread_node(state: retrieval, runtime: Runtime[AXAContext], config: RunnableConfig):
    """Explicitly invoke the local revision tool and preserve the old draft on failure."""
    if state['revision_count'] >= state['max_revisions']:
        return {'stop_reason': 'revision_limit', 'review_decision': 'cancel'}
    update = await invoke_revision_tool(state, runtime, config, state['human_feedback'])
    if update.get('revision_error'):
        return {**update, 'stop_reason': 'revision_error', 'review_decision': 'failed',
                'human_approved': False, 'revision_count': state['revision_count'] + 1}
    return {**update, 'revision_count': state['revision_count'] + 1, 'human_approved': None}


def writing_memory_state(state, runtime):
    return state if runtime.context.memory_enabled else {**state, 'writing_preferences': []}


async def propose_preference_memory(state: retrieval, runtime: Runtime[AXAContext], config: RunnableConfig):
    """Propose only from verified human feedback, after the human accepts the thread."""
    if not runtime.context.memory_enabled:
        return {'preference_memory_status': 'disabled', 'preference_proposals': []}
    verified = state.get('human_revision_verification') or {}
    if (not state.get('human_approved') or state.get('human_revision_status') != 'verified'
            or not state.get('human_feedback') or verified.get('thread_sha256') !=
            hashlib.sha256(state.get('current_thread', '').encode('utf-8')).hexdigest()):
        return {'preference_memory_status': 'not_eligible', 'preference_proposals': []}
    try:
        proposals = await infer_preferences(state['human_feedback'], state.get('writing_preferences', []),
                                             runtime.context.llm, config)
        return {'preference_proposals': proposals,
                'preference_memory_status': 'proposed' if proposals else 'no_proposals',
                'preference_memory_error': ''}
    except Exception as error:
        print(f'Preference inference skipped: {error}', file=sys.stderr)
        return {'preference_proposals': [], 'preference_memory_status': 'error',
                'preference_memory_error': str(error)}


def approve_preference_memory(state: retrieval, runtime: Runtime[AXAContext]):
    if not runtime.context.memory_enabled or not state.get('preference_proposals'):
        return {}
    try:
        decisions = confirm_preferences(state['preference_proposals'], state.get('preference_memory_path') or
                                          runtime.context.memory_path or DEFAULT_MEMORY_PATH)
        return {'preference_decisions': decisions, 'preference_memory_status':
                'saved' if any(d['decision'] in ('saved', 'already_saved') for d in decisions) else 'declined'}
    except Exception as error:
        print(f'Could not save preference memory: {error}. Your thread is preserved.', file=sys.stderr)
        return {'preference_memory_status': 'error', 'preference_memory_error': str(error)}


async def dispatch_preference_memory(state: retrieval, runtime: Runtime[AXAContext]):
    """Use explicit async UI consent when supplied; retain terminal consent for CLI."""
    if (runtime.context.memory_enabled and state.get('preference_proposals')
            and runtime.context.preference_handler is not None):
        try:
            return await runtime.context.preference_handler(state)
        except Exception as error:
            return {'preference_memory_status': 'error', 'preference_memory_error': str(error)}
    return approve_preference_memory(state, runtime)


async def invoke_revision_tool(state, runtime, config, feedback, *, automatic=False, regenerate=False):
    state = writing_memory_state(state, runtime)
    manual = not automatic and not regenerate
    plan = None
    verification = None
    history = []
    if manual:
        try:
            plan = await build_revision_checklist({**state, 'human_feedback': feedback}, runtime.context.llm, config)
        except Exception as error:
            return {'revision_error': f'Human revision planning failed: {error}', 'revision_tool_attempts': 0,
                    'human_revision_status': 'planning_error', 'human_revision_plan': None,
                    'human_revision_verification': {'passed': False, 'issues': [str(error)]}}
        state = {**state, 'human_feedback': feedback, 'human_revision_plan': plan}
        print('\nHuman revision checklist:', flush=True)
        for item in plan['requirements']:
            print(f"  {item['requirement_id']}: {item['request']}", flush=True)
    revision_tool = make_regeneration_tool(state, runtime.context.llm) if regenerate else make_revision_tool(
        state, runtime.context.llm, automatic=automatic)
    correction = None
    for attempt in range(1, MAX_REVISION_TOOL_RETRIES + 2):
        verification = None
        arguments = {'feedback': feedback}
        if correction is not None:
            arguments['correction'] = correction
        try:
            update = await revision_tool.ainvoke(arguments, config=config)
            if manual:
                try:
                    verification = await verify_human_revision(state, update, plan,
                        runtime.context.critic_llm or runtime.context.llm, config)
                except Exception as error:
                    verification = {'passed': False, 'issues': [f'Verification could not be completed: {error}']}
                history.append({'attempt': attempt, 'feedback': feedback, 'plan': plan,
                                'verification': verification, 'candidate_posts': update.get('thread_posts', [])})
                if not verification['passed']:
                    raise DraftValidationError('Human revision verification failed. ' + ' '.join(verification['issues']),
                        issues=[{'field': 'human_revision', 'problem': issue} for issue in verification['issues']],
                        previous_output={'posts': update.get('thread_posts', []), 'complete': update.get('complete'),
                                         'reason': update.get('draft_reason')})
            break
        except Exception as error:
            if manual and verification is None:
                verification = {'passed': False, 'issues': [str(error)]}
                history.append({'attempt': attempt, 'feedback': feedback, 'plan': plan,
                                'verification': verification})
            if isinstance(error, DraftValidationError):
                correction = make_draft_correction(error, state)
            if attempt == MAX_REVISION_TOOL_RETRIES + 1:
                return {'revision_error': str(error),
                        'revision_tool_attempts': attempt,
                        **({'human_revision_status': 'failed', 'human_revision_plan': plan,
                            'human_revision_verification': verification or {'passed': False, 'issues': [str(error)]},
                            'human_revision_history': history} if manual else {})}
            print(f'Revision tool failed: {error}. Retrying ({attempt}/{MAX_REVISION_TOOL_RETRIES})...',
                  file=sys.stderr)
    return {**update, 'revision_error': '', 'revision_tool_attempts': attempt,
            **({'human_revision_status': 'verified', 'human_revision_plan': plan,
                'human_revision_verification': verification, 'human_revision_history': history} if manual else {})}


def route_after_review(state: retrieval):
    if state['review_decision'] == 'revise':
        return 'revise'
    return 'remember' if state['review_decision'] == 'approve' and state.get('human_revision_status') == 'verified' else 'end'


def route_after_feedback(state: retrieval):
    return 'end' if state['review_decision'] == 'cancel' else 'revise'


def route_after_revision(state: retrieval):
    if state['stop_reason'] == 'revision_error':
        return 'failed'
    return 'end' if state['stop_reason'] == 'revision_limit' else 'review'

# Graph Construction
axa_graph = StateGraph(retrieval, context_schema=AXAContext)
axa_graph.add_node("Get Documents", get_fps_lg)
axa_graph.add_edge(START, "Get Documents")
axa_graph.add_node("Chunk Documents", chunk_documents_lg)
axa_graph.add_edge("Get Documents", "Chunk Documents")
axa_graph.add_node("init_llm", init_llm)
axa_graph.add_edge("Chunk Documents", "init_llm")
axa_graph.add_node("gen_query", gen_query)
axa_graph.add_edge("init_llm", "gen_query")
axa_graph.add_node("retrieve_chunks", retrieve_chunks)
axa_graph.add_edge("gen_query", "retrieve_chunks")
axa_graph.add_node("gen_thread", gen_thread)
axa_graph.add_conditional_edges("retrieve_chunks", route_after_retrieval,
                                {'generate': 'gen_thread', 'revise': 'auto_revise_thread',
                                 'regenerate': 'plan_regeneration'})
axa_graph.add_node("human_review", dispatch_human_review)
axa_graph.add_node("critique_thread", critique_thread)
axa_graph.add_conditional_edges("gen_thread", route_after_thread,
                                {"complete": "critique_thread", "incomplete": "gen_query"})
axa_graph.add_conditional_edges("critique_thread", route_after_critic,
                                {'correct': 'prepare_critic_revision', 'review': 'human_review'})
axa_graph.add_node('prepare_critic_revision', prepare_critic_revision)
axa_graph.add_conditional_edges('prepare_critic_revision', route_critic_correction,
                                {'search': 'gen_query', 'revise': 'auto_revise_thread',
                                 'regenerate': 'plan_regeneration'})
axa_graph.add_node('plan_regeneration', plan_regeneration)
axa_graph.add_conditional_edges('plan_regeneration', route_after_regeneration_plan,
                                {'review': 'human_review', 'generate': 'auto_regenerate_thread'})
axa_graph.add_node('auto_regenerate_thread', auto_regenerate_thread)
axa_graph.add_conditional_edges('auto_regenerate_thread', route_after_auto_revision,
                                {'critic': 'critique_thread', 'review': 'human_review'})
axa_graph.add_node('auto_revise_thread', auto_revise_thread)
axa_graph.add_conditional_edges('auto_revise_thread', route_after_auto_revision,
                                {'critic': 'critique_thread', 'review': 'human_review'})
axa_graph.add_node("human_revision", dispatch_human_revision)
axa_graph.add_conditional_edges("human_review", route_after_review,
                                {"end": END, "revise": "human_revision", 'remember': 'propose_preference_memory'})
axa_graph.add_node('propose_preference_memory', propose_preference_memory)
axa_graph.add_node('approve_preference_memory', dispatch_preference_memory)
axa_graph.add_edge('propose_preference_memory', 'approve_preference_memory')
axa_graph.add_edge('approve_preference_memory', END)
axa_graph.add_node("revise_thread", revise_thread_node)
axa_graph.add_conditional_edges("human_revision", route_after_feedback,
                                {"end": END, "revise": "revise_thread"})
axa_graph.add_conditional_edges("revise_thread", route_after_revision,
                                {"end": END, "review": "critique_thread", 'failed': 'human_review'})

# Compile Graph (Checkpointing Defferred to run_axa() )
axa = axa_graph.compile()

def build_arg_parser():
    parser = argparse.ArgumentParser(description='Load a paper and optionally generate an evidence-backed thread.')
    parser.add_argument('--article', help='peptic, vitamins, andromeda, preoxi, prevent, or challenge (prompts if omitted)')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'chunks.json')
    parser.add_argument('--generate', action='store_true', help='Run LLM query/retrieval/drafting nodes.')
    parser.add_argument('--model', help='Chat model; otherwise use OPENAI_CHAT_MODEL in .env.')
    parser.add_argument('--keyword-only', action='store_true', help='Use BM25 retrieval; the LLM still uses the API.')
    parser.add_argument('--mode', choices=['keyword', 'semantic', 'hybrid'])
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--max-iterations', type=int, default=3)
    parser.add_argument('--review', action='store_true', help='Interactively review and revise the draft.')
    parser.add_argument('--no-memory', action='store_true', help='Disable preference loading, inference, and saving.')
    parser.add_argument('--memory-path', type=Path, help='Separate local preference database (default user_preferences.db).')
    parser.add_argument('--max-revisions', type=int, default=3)
    parser.add_argument('--thread-file', type=Path, help='Optional existing UTF-8 draft.')
    parser.add_argument('--task-file', type=Path, help='Optional UTF-8 writing instructions.')
    parser.add_argument('--thread-id', type=str, help='Persistent thread ID; resume if already saved in SQLite.')
    parser.add_argument('--critic-model', help='Optional separate critic model; defaults to the generator model.')
    parser.add_argument('--critic-timeout', type=float, default=1200,
                        help='Seconds per in-loop critic/auditor request (default: 1200).')
    parser.add_argument('--no-critic', action='store_true', help='Disable critic scoring and automatic corrections.')
    parser.add_argument('--manual-review', action='store_true',
                        help='Score once, defer independent verification/manual revision, and skip automatic corrections; science scores remain capped at 5.')
    parser.add_argument('--critic-iterations', type=int, default=5, help='Maximum automatic critic correction rounds.')
    parser.add_argument('--critic-target', type=float, default=9.0, help='Target average critic score.')
    parser.add_argument('--min-posts', type=int, default=5)
    parser.add_argument('--target-posts', type=int, default=8)
    parser.add_argument('--max-posts', type=int, default=10)
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()

    initial_state = {
        "fps": get_fps(args.article) if args.article else [],
        "chunks": [],
        "retrieved_chunks": [],
        "chunk_size": 1000,
        "overlap": 200,
        "startidx": {"main_idx": 0, "supp_idx": 0, "misc_idx": 0},
        "max_iterations": args.max_iterations,
        "max_revisions": args.max_revisions,
        'max_critic_iterations': args.critic_iterations, 'critic_target_score': args.critic_target,
        'manual_review': args.manual_review,
        'min_posts': args.min_posts, 'target_posts': args.target_posts, 'max_posts': args.max_posts,
        "task_prompt": args.task_file.read_text(encoding='utf-8') if args.task_file else DEFAULT_THREAD_TASK,
        "current_thread": args.thread_file.read_text(encoding='utf-8') if args.thread_file else '',
    }

    if args.generate:
        final_state = asyncio.run(run_axa(initial_state, model_name=args.model,
                                          keyword_only=args.keyword_only, mode=args.mode, k=args.k,
                                          review=args.review, thread_id=args.thread_id,
                                          critic_model_name=args.critic_model, critic_enabled=not args.no_critic,
                                          critic_timeout=args.critic_timeout,
                                          memory_enabled=not args.no_memory, memory_path=args.memory_path))
        print(json.dumps({key: final_state.get(key) for key in (
            'iteration', 'complete', 'stop_reason',
            'critic_review', 'critic_status', 'critic_error', 'critic_loop_status', 'critic_iteration',
            'critic_action', 'regeneration_count', 'regeneration_error'
        )}, ensure_ascii=False, indent=2))
        print(format_thread_preview(final_state), flush=True)
    else:
        # Preserve the credential-free ingestion command.
        initial_state.update(get_fps_lg(initial_state))
        final_state = {**initial_state, **chunk_documents_lg(initial_state)}
    export_chunks(final_state['chunks'], args.output)
    print(f"Exported {len(final_state['chunks'])} chunks to {args.output}")
