from langgraph.graph import START, END, StateGraph
from utils.document_utils import load_document, chunk_document, get_fps
from typing import TypedDict, Annotated, Any
from operator import add
from pathlib import Path
import argparse
import json
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from tempfile import TemporaryDirectory
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.exceptions import OutputParserException
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from utils.query_utils import DEFAULT_THREAD_TASK, create_query_model, make_query_node
from utils.mcp_utils import model_server_environment

BASE = Path(__file__).resolve().parent
MAX_REVISION_TOOL_RETRIES = 3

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


class ThreadPost(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    text: str = Field(min_length=1, max_length=280,
                      description='One post, including any numbering, at most 280 characters.')
    chunk_ids: list[str] = Field(min_length=1,
                                description='Evidence chunk IDs supporting the claims in this post.')


class ThreadDraft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    posts: list[ThreadPost] = Field(min_length=1, max_length=8)
    complete: bool = Field(description='Whether the task is covered using the available evidence.')
    reason: str = Field(min_length=1, max_length=500,
                        description='Briefly explain completion or the evidence still missing.')


class DraftValidationError(ValueError):
    """An output defect that can be described to the model on the next attempt."""

    def __init__(self, message, *, issues, previous_output=None):
        super().__init__(message)
        self.correction = {'issues': issues, 'previous_output': previous_output}


def draft_output_error(error, previous_output=None):
    if isinstance(error, ValidationError):
        issues = [{'field': '.'.join(map(str, item['loc'])),
                   'problem': item['msg'], 'type': item['type']}
                  for item in error.errors(include_url=False)]
    else:
        issues = [{'field': 'output', 'problem': 'Return valid JSON matching the required ThreadDraft schema.'}]
    return DraftValidationError('Generated thread output failed validation.', issues=issues,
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
    """Initialize the shared chat model and defaults before the drafting loop."""
    if runtime.context.llm is None:
        load_dotenv(BASE / '.env')
        runtime.context.llm = create_query_model(runtime.context.model_name)
    max_iterations = state.get('max_iterations', 3)
    if type(max_iterations) is not int or not 1 <= max_iterations <= 20:
        raise ValueError('max_iterations must be an integer between 1 and 20.')
    if type(runtime.context.k) is not int or not 1 <= runtime.context.k <= 20:
        raise ValueError('k must be an integer between 1 and 20.')
    max_revisions = state.get('max_revisions', 3)
    if type(max_revisions) is not int or not 0 <= max_revisions <= 20:
        raise ValueError('max_revisions must be an integer between 0 and 20.')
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
        'draft_reason': '',
    }


async def gen_query(state: retrieval, runtime: Runtime[AXAContext]):
    """Choose one next search from the task, current draft, and evidence gaps."""
    if state['iteration'] >= state['max_iterations']:
        raise ValueError('Retrieval iteration limit reached.')
    query_node = make_query_node(runtime.context.llm)
    update = await query_node({
        'task_prompt': state['task_prompt'], 'current_thread': state['current_thread'],
        'query_history': state['query_history'],
        'evidence': state.get('retrieved_chunks', []),
        'draft_reason': state.get('draft_reason', ''),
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
            'env': model_server_environment(),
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
    return await generate_draft(state, runtime.context.llm)


async def generate_draft(state: retrieval, llm, *, correction=None):
    """Generate and validate a complete replacement draft against known evidence."""
    evidence = state.get('retrieved_chunks', [])
    if not evidence:
        return {'complete': False, 'stop_reason': 'no_evidence'}
    writer = llm.with_structured_output(ThreadDraft, method='json_schema')
    messages = [
        SystemMessage(content=(BASE / 'prompts' / 'thread_generator.txt').read_text(encoding='utf-8')),
        HumanMessage(content=json.dumps({
            'task': state['task_prompt'], 'current_draft_thread': state['current_thread'],
            'human_feedback': state['human_feedback'],
            'revision_correction': correction,
            'evidence': [{**chunk, 'fp': str(chunk['fp'])} for chunk in evidence],
        }, ensure_ascii=False)),
    ]
    try:
        output = await writer.ainvoke(messages)
    except (ValidationError, OutputParserException, json.JSONDecodeError) as error:
        raise draft_output_error(error, getattr(error, 'llm_output', None)) from error
    try:
        draft = ThreadDraft.model_validate(output)
    except ValidationError as error:
        raise draft_output_error(error, output) from error
    known_ids = {chunk['chunk_id'] for chunk in evidence}
    issues = []
    for index, post in enumerate(draft.posts):
        unknown_ids = set(post.chunk_ids) - known_ids
        if unknown_ids:
            issues.append({'field': f'posts.{index}.chunk_ids',
                           'problem': 'Cited chunk IDs were not retrieved.',
                           'invalid_ids': sorted(unknown_ids)})
    if issues:
        raise DraftValidationError('Generated thread cites chunk IDs that were not retrieved.',
                                   issues=issues, previous_output=draft.model_dump())
    stop_reason = 'complete' if draft.complete else (
        'iteration_limit' if state['iteration'] >= state['max_iterations'] else 'needs_evidence'
    )
    return {'current_thread': '\n\n'.join(post.text for post in draft.posts),
            'thread_posts': [post.model_dump() for post in draft.posts],
            'complete': draft.complete, 'stop_reason': stop_reason,
            'draft_reason': draft.reason}


def route_after_thread(state: retrieval):
    if state['complete'] or state['stop_reason'] == 'no_evidence':
        return 'complete'
    return 'complete' if state['iteration'] >= state['max_iterations'] else 'incomplete'


async def run_axa(initial_state, *, llm=None, model_name=None, keyword_only=False,
                  mode=None, k=5, search_tool=None, review=False, callbacks=None):
    """Run ingestion and bounded drafting, cleaning up the MCP server afterward."""
    async with AsyncExitStack() as stack:
        context = AXAContext(llm=llm, model_name=model_name, keyword_only=keyword_only,
                             search_mode=mode, k=k, search_tool=search_tool, stack=stack,
                             review_enabled=review)
        try:
            return await axa.ainvoke(initial_state, context=context, config={
                'recursion_limit': (3 * initial_state.get('max_iterations', 3)
                                    + 3 * initial_state.get('max_revisions', 3) + 15),
                'callbacks': callbacks or [],
            })
        finally:
            if context.session_task is not None:
                context.session_stop.set()
                await context.session_task

def human_review(state: retrieval, runtime: Runtime[AXAContext]):
    """Print the current draft and evidence for human review."""
    if not runtime.context.review_enabled or not state.get('current_thread'):
        return {'review_decision': 'skip'}
    print("\n=== Current Draft Thread ===\n")
    print(state.get('current_thread', 'No draft yet.'))
    print(f"\nDraft status: {state['stop_reason']} — {state.get('draft_reason', '')}")
    for post in state.get('thread_posts', []):
        print(f"Sources for {post['text']}: {', '.join(post['chunk_ids'])}")
    for chunk in state.get('retrieved_chunks', []):
        print(f"\n[{chunk['chunk_id']}] {chunk['document_name']}\n{chunk['chunk_text']}")
    while True:
        try:
            approval = input('Accept draft [Y], request revision [N], or cancel [C]? ').strip().lower()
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
        print('Enter Y, N, or C.')


def human_revision(state: retrieval):
    """Collect reviewer instructions; revision is a separate tool invocation."""
    while True:
        try:
            feedback = input('What should change? (C to cancel): ').strip()
        except (EOFError, KeyboardInterrupt):
            feedback = 'c'
        if feedback.lower() in ('c', 'cancel'):
            return {'review_decision': 'cancel', 'stop_reason': 'human_cancelled'}
        if feedback:
            return {'human_feedback': feedback}
        print('Please enter feedback, or C to cancel.')


def make_revision_tool(state: retrieval, llm):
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
        return await generate_draft({**state, 'human_feedback': feedback.strip()}, llm,
                                    correction=correction)
    return revise_thread


async def revise_thread_node(state: retrieval, runtime: Runtime[AXAContext], config: RunnableConfig):
    """Explicitly invoke the local revision tool and preserve the old draft on failure."""
    if state['revision_count'] >= state['max_revisions']:
        return {'stop_reason': 'revision_limit', 'review_decision': 'cancel'}
    revision_tool = make_revision_tool(state, runtime.context.llm)
    correction = None
    for attempt in range(1, MAX_REVISION_TOOL_RETRIES + 2):
        arguments = {'feedback': state['human_feedback']}
        if correction is not None:
            arguments['correction'] = correction
        try:
            update = await revision_tool.ainvoke(arguments, config=config)
            break
        except Exception as error:
            if isinstance(error, DraftValidationError):
                correction = {**error.correction,
                              'allowed_chunk_ids': sorted(c['chunk_id'] for c in state['retrieved_chunks']),
                              'required_schema': ThreadDraft.model_json_schema()}
            if attempt == MAX_REVISION_TOOL_RETRIES + 1:
                return {'stop_reason': 'revision_error', 'revision_error': str(error),
                        'review_decision': 'cancel', 'human_approved': False,
                        'revision_count': state['revision_count'] + 1,
                        'revision_tool_attempts': attempt}
            print(f'Revision tool failed: {error}. Retrying ({attempt}/{MAX_REVISION_TOOL_RETRIES})...',
                  file=sys.stderr)
    return {**update, 'revision_count': state['revision_count'] + 1,
            'human_approved': None, 'revision_error': '', 'revision_tool_attempts': attempt}


def route_after_review(state: retrieval):
    return 'revise' if state['review_decision'] == 'revise' else 'end'


def route_after_feedback(state: retrieval):
    return 'end' if state['review_decision'] == 'cancel' else 'revise'


def route_after_revision(state: retrieval):
    return 'end' if state['stop_reason'] in ('revision_error', 'revision_limit') else 'review'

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
axa_graph.add_edge("retrieve_chunks", "gen_thread")
axa_graph.add_node("human_review", human_review)
axa_graph.add_conditional_edges("gen_thread", route_after_thread,
                                {"complete": "human_review", "incomplete": "gen_query"})
axa_graph.add_node("human_revision", human_revision)
axa_graph.add_conditional_edges("human_review", route_after_review,
                                {"end": END, "revise": "human_revision"})
axa_graph.add_node("revise_thread", revise_thread_node)
axa_graph.add_conditional_edges("human_revision", route_after_feedback,
                                {"end": END, "revise": "revise_thread"})
axa_graph.add_conditional_edges("revise_thread", route_after_revision,
                                {"end": END, "review": "human_review"})
axa = axa_graph.compile()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Load a paper and optionally generate an evidence-backed thread.')
    parser.add_argument('--article', help='peptic, vitamins, or andromeda (prompts if omitted)')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'chunks.json')
    parser.add_argument('--generate', action='store_true', help='Run LLM query/retrieval/drafting nodes.')
    parser.add_argument('--model', help='Chat model; otherwise use OPENAI_CHAT_MODEL in .env.')
    parser.add_argument('--keyword-only', action='store_true', help='Use BM25 retrieval; the LLM still uses the API.')
    parser.add_argument('--mode', choices=['keyword', 'semantic', 'hybrid'])
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--max-iterations', type=int, default=3)
    parser.add_argument('--review', action='store_true', help='Interactively review and revise the draft.')
    parser.add_argument('--max-revisions', type=int, default=3)
    parser.add_argument('--thread-file', type=Path, help='Optional existing UTF-8 draft.')
    parser.add_argument('--task-file', type=Path, help='Optional UTF-8 writing instructions.')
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
        "task_prompt": args.task_file.read_text(encoding='utf-8') if args.task_file else DEFAULT_THREAD_TASK,
        "current_thread": args.thread_file.read_text(encoding='utf-8') if args.thread_file else '',
    }

    if args.generate:
        final_state = asyncio.run(run_axa(initial_state, model_name=args.model,
                                          keyword_only=args.keyword_only, mode=args.mode, k=args.k,
                                          review=args.review))
        print(json.dumps({key: final_state[key] for key in (
            'current_thread', 'thread_posts', 'iteration', 'complete', 'stop_reason'
        )}, ensure_ascii=False, indent=2))
    else:
        # Preserve the credential-free ingestion command.
        initial_state.update(get_fps_lg(initial_state))
        final_state = {**initial_state, **chunk_documents_lg(initial_state)}
    export_chunks(final_state['chunks'], args.output)
    print(f"Exported {len(final_state['chunks'])} chunks to {args.output}")
