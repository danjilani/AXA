"""Local AXA review workspace. Run: python axa_web.py, then open localhost:8000."""
import asyncio
from contextlib import asynccontextmanager
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import AXA
from utils.mcp_utils import model_server_environment
from utils.query_utils import DEFAULT_THREAD_TASK
from utils.thread_display import number_posts, save_thread_artifacts
from utils.preference_utils import (DEFAULT_MEMORY_PATH, list_preferences, change_preference,
                                    validate_preference_choices, apply_preference_choices)

BASE = Path(__file__).resolve().parent
STATIC = BASE / 'web'
RUNS = BASE / 'results' / 'web'
SUPPORTED = {'.pdf', '.txt', '.md', '.docx', '.html', '.htm'}
MAX_UPLOAD = 64 * 1024 * 1024
MEMORY_PATH = DEFAULT_MEMORY_PATH
load_dotenv(BASE / '.env')


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    model: str = Field(default='axa-local', min_length=1, max_length=150)
    endpoint: str = Field(default='http://localhost:11434/v1', max_length=500)
    embedding_model: str = Field(default='embeddinggemma', min_length=1, max_length=150)
    mode: str = 'hybrid'
    k: int = Field(default=5, ge=1, le=20)
    iterations: int = Field(default=3, ge=1, le=20)
    target_posts: int = Field(default=8, ge=5, le=10)
    chunk_size: int = Field(default=1000, ge=200, le=5000)
    overlap: int = Field(default=200, ge=0, le=2000)
    critic_enabled: bool = True
    manual_review: bool = True
    critic_iterations: int = Field(default=5, ge=0, le=20)
    critic_target: float = Field(default=9, ge=1, le=10)
    timeout: int = Field(default=300, ge=10, le=3600)
    critic_timeout: int = Field(default=1200, ge=10, le=3600)
    max_revisions: int = Field(default=5, ge=0, le=20)
    memory_enabled: bool = True
    instructions: str = Field(default=DEFAULT_THREAD_TASK, min_length=1, max_length=6000)

    @model_validator(mode='after')
    def validate_config(self):
        from urllib.parse import urlparse
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Use an HTTP(S) API endpoint without embedded credentials.')
        if self.mode not in ('hybrid', 'keyword', 'semantic'):
            raise ValueError('Choose hybrid, keyword, or semantic retrieval.')
        if self.overlap >= self.chunk_size:
            raise ValueError('Chunk overlap must be smaller than chunk size.')
        return self


def library_cases():
    """Offer only paper/supplement sources, never ground-truth tweets."""
    cases = {}
    root = BASE / 'documents'
    if root.exists():
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or not (directory / 'paper').is_dir():
                continue
            def sources(folder):
                found = sorted(p for p in folder.glob('*') if p.is_file() and p.suffix.lower() in SUPPORTED)
                # Downloaded corpora often contain PDF + extracted text of one paper.
                return [p for p in found if p.suffix.lower() == '.txt'] or found
            main = sources(directory / 'paper')
            if main:
                cases[directory.name] = main + sources(directory / 'supplementary')
    return cases


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


class Job:
    def __init__(self, run_id, settings, title, *, demo=False):
        self.id, self.settings, self.title = run_id, settings, title
        self.demo = demo
        self.status, self.stage = 'running', 'Preparing documents'
        self.state, self.events, self.comments = {}, [], []
        self.error = ''
        self.created = datetime.now(timezone.utc).isoformat()
        self.elapsed = 0.0
        self.started = time.monotonic()
        self.tokens = {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0}
        self.model_calls = 0
        self.queue = asyncio.Queue(maxsize=1)
        self.task = None

    @property
    def folder(self):
        return RUNS / self.id

    def event(self, text, kind='info'):
        self.events.append({'text': str(text)[:1000], 'kind': kind,
                            'time': datetime.now(timezone.utc).isoformat()})
        self.events = self.events[-80:]

    def snapshot(self):
        state = self.state
        chunks = {c['chunk_id']: c for c in state.get('retrieved_chunks', [])}
        posts = number_posts(state.get('thread_posts', []))
        return {'id': self.id, 'title': self.title, 'created': self.created,
                'status': self.status, 'stage': self.stage, 'demo': self.demo,
                'error': self.error, 'posts': posts,
                'evidence': [{k: c.get(k, '') for k in ('chunk_id', 'chunk_text', 'document_name', 'source_relevance')}
                             for c in chunks.values()],
                'critic': state.get('critic_review'), 'critic_status': state.get('critic_status'),
                'critic_error': state.get('critic_error'),
                'verification': state.get('human_revision_verification'),
                'revision_error': state.get('revision_error'),
                'revision_count': state.get('revision_count', 0),
                'approved': state.get('human_approved') is True,
                'memory': {'enabled': self.settings.memory_enabled and not self.demo,
                           'status': state.get('preference_memory_status', 'not_run'),
                           'error': state.get('preference_memory_error', ''),
                           'proposals': state.get('preference_proposals', []),
                           'decisions': state.get('preference_decisions', []),
                           'loaded_count': len(state.get('writing_preferences', []))},
                'max_revisions': self.settings.max_revisions,
                'elapsed_seconds': round(self.elapsed + (time.monotonic() - self.started
                                         if self.status in ('running', 'revising') else 0), 1),
                'tokens': self.tokens, 'model_calls': self.model_calls,
                'comments': self.comments, 'events': self.events,
                'settings': self.settings.model_dump()}

    def persist(self):
        if self.demo:
            return
        write_json(self.folder / 'run.json', self.snapshot())
        write_json(self.folder / 'state.json', self.state)


JOBS = {}


def get_job(run_id):
    if not re.fullmatch(r'[a-f0-9]{32}', run_id):
        raise HTTPException(404, 'Run not found.')
    if run_id not in JOBS:
        metadata = RUNS / run_id / 'run.json'
        if not metadata.exists():
            raise HTTPException(404, 'Run not found.')
        saved = json.loads(metadata.read_text(encoding='utf-8'))
        # Runs created before browser memory support must retain their old behavior.
        saved['settings'].setdefault('memory_enabled', False)
        job = Job(run_id, Settings(**saved['settings']), saved['title'])
        for name in ('state',):
            setattr(job, name, json.loads((job.folder / f'{name}.json').read_text(encoding='utf-8')))
        for name in ('created', 'events', 'comments', 'tokens', 'model_calls', 'error'):
            setattr(job, name, saved.get(name, getattr(job, name)))
        job.elapsed = saved.get('elapsed_seconds', 0)
        job.status = saved['status'] if saved['status'] in ('accepted', 'cancelled', 'error') else 'paused'
        job.stage = 'Ready to resume' if job.status == 'paused' else saved['stage']
        JOBS[run_id] = job
    return JOBS[run_id]


class WebTrace(BaseCallbackHandler):
    def __init__(self, job):
        self.job = job
        self.loop = asyncio.get_running_loop()

    def dispatch(self, callback):
        self.loop.call_soon_threadsafe(callback)

    def record(self, entry):
        with (self.job.folder / 'trace.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': datetime.now(timezone.utc).isoformat(), **entry},
                                    ensure_ascii=False, default=str) + '\n')

    def on_chat_model_start(self, serialized, messages, **kwargs):
        entry = {'event': 'model_start', 'run_id': str(kwargs.get('run_id')),
                 'messages': [[{'role': m.type, 'content': m.content} for m in batch] for batch in messages]}
        self.dispatch(lambda: self.record(entry))

    def on_chain_start(self, serialized, inputs, **kwargs):
        node = (kwargs.get('metadata') or {}).get('langgraph_node')
        if node:
            self.dispatch(lambda: setattr(self.job, 'stage', {
                'Chunk Documents': 'Reading and chunking your paper', 'gen_query': 'Planning the next search',
                'retrieve_chunks': 'Searching evidence through MCP', 'gen_thread': 'Writing the thread',
                'critique_thread': 'Reviewing thread quality', 'revise_thread': 'Applying and verifying your feedback',
                'auto_revise_thread': 'Refining the draft', 'plan_regeneration': 'Planning a fresh draft',
                'auto_regenerate_thread': 'Regenerating the thread',
                'propose_preference_memory': 'Inferring reusable writing preferences',
                'approve_preference_memory': 'Reviewing suggested preferences',
            }.get(node, node.replace('_', ' ').capitalize())))

    def on_chain_end(self, outputs, **kwargs):
        if not isinstance(outputs, dict):
            return
        update = {key: copy.deepcopy(outputs[key]) for key in (
            'thread_posts', 'current_thread', 'retrieved_chunks', 'critic_review', 'critic_status',
            'critic_error', 'human_revision_verification', 'revision_error', 'revision_count',
            'human_approved', 'preference_memory_status', 'preference_memory_error',
            'preference_proposals', 'preference_decisions', 'writing_preferences') if key in outputs}
        def apply():
            if 'retrieved_chunks' in update:
                chunks = {c['chunk_id']: c for c in self.job.state.get('retrieved_chunks', [])}
                chunks.update({c['chunk_id']: c for c in update['retrieved_chunks']})
                update['retrieved_chunks'] = list(chunks.values())
            self.job.state.update(update)
        self.dispatch(apply)

    def on_llm_end(self, response, **kwargs):
        usages = [getattr(getattr(g, 'message', None), 'usage_metadata', None)
                  for batch in response.generations for g in batch]
        def apply():
            self.job.model_calls += 1
            for usage in usages:
                if usage:
                    for name in self.job.tokens:
                        self.job.tokens[name] += usage.get(name, 0)
            self.job.event('Model response received')
            self.record({'event': 'model_end', 'run_id': str(kwargs.get('run_id')), 'usage': usages,
                         'outputs': [g.text for batch in response.generations for g in batch]})
        self.dispatch(apply)

    def on_llm_error(self, error, **kwargs):
        self.dispatch(lambda: self.record({'event': 'model_error', 'error': str(error),
                                          'run_id': str(kwargs.get('run_id'))}))

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.dispatch(lambda: self.job.event(f'Tool: {(serialized or {}).get("name", "retrieval")}'))
        self.dispatch(lambda: self.record({'event': 'tool_start', 'name': (serialized or {}).get('name'),
                                          'arguments': kwargs.get('inputs', input_str),
                                          'run_id': str(kwargs.get('run_id'))}))

    def on_tool_end(self, output, **kwargs):
        self.dispatch(lambda: self.record({'event': 'tool_end', 'output': output,
                                          'run_id': str(kwargs.get('run_id'))}))

    def on_tool_error(self, error, **kwargs):
        self.dispatch(lambda: self.job.event(f'Tool error: {error}', 'error'))
        self.dispatch(lambda: self.record({'event': 'tool_error', 'error': str(error),
                                          'run_id': str(kwargs.get('run_id'))}))


async def execute(job, initial=None):
    job.status = 'running'
    job.started = time.monotonic()
    job.error = ''
    job.persist()

    async def review(state):
        job.elapsed += time.monotonic() - job.started
        job.state = copy.deepcopy(state)
        job.status, job.stage = 'awaiting_review', 'Your review'
        job.event('Draft ready. Inspect evidence, request a revision, or accept and save.')
        job.persist()
        decision = await job.queue.get()
        job.started = time.monotonic()
        job.status = 'revising' if decision['action'] == 'revise' else 'running'
        job.stage = 'Applying your feedback' if decision['action'] == 'revise' else 'Saving your thread'
        return ({'human_feedback': decision['feedback'], 'human_approved': False, 'review_decision': 'revise'}
                if decision['action'] == 'revise' else
                {'human_approved': decision['action'] == 'accept', 'review_decision':
                 'approve' if decision['action'] == 'accept' else 'cancel',
                 'stop_reason': 'human_approved' if decision['action'] == 'accept' else 'human_cancelled'})

    async def preference_review(state):
        job.elapsed += time.monotonic() - job.started
        job.state = copy.deepcopy(state)
        # Thread acceptance and memory approval are separate decisions. Make the
        # accepted thread downloadable even while preference consent is pending.
        save_thread_artifacts(job.state, job.folder)
        job.status, job.stage = 'awaiting_memory', 'Choose preferences to remember'
        job.event('Thread accepted. Writing preferences require separate save approval.')
        job.persist()
        decision = await job.queue.get()
        job.started = time.monotonic()
        job.status, job.stage = 'running', 'Finishing preference review'
        decisions = apply_preference_choices(state.get('preference_proposals', []),
                                              decision['choices'], MEMORY_PATH)
        return {'preference_decisions': decisions, 'preference_memory_status':
                'saved' if any(d['decision'] in ('saved', 'already_saved') for d in decisions) else 'declined',
                'preference_memory_error': ''}

    try:
        settings = job.settings
        key = os.getenv('OPENAI_API_KEY') or 'ollama'
        llm = ChatOpenAI(model=settings.model, base_url=settings.endpoint, api_key=key,
                         temperature=0.4, timeout=settings.timeout, max_retries=1)
        environment = {**model_server_environment(), 'OPENAI_API_KEY': key,
                       'OPENAI_BASE_URL': settings.endpoint,
                       'OPENAI_EMBEDDING_MODEL': settings.embedding_model}
        job.state = await AXA.run_axa(initial, llm=llm, mode=settings.mode,
            keyword_only=settings.mode == 'keyword', k=settings.k,
            review=True, review_handler=review, callbacks=[WebTrace(job)],
            thread_id=job.id, checkpoint_path=job.folder / 'checkpoint.sqlite',
            critic_enabled=settings.critic_enabled, critic_timeout=settings.critic_timeout,
            memory_enabled=settings.memory_enabled, memory_path=MEMORY_PATH,
            preference_handler=preference_review, mcp_environment=environment)
        job.elapsed += time.monotonic() - job.started
        job.status = 'accepted' if job.state.get('human_approved') else 'cancelled'
        job.stage = 'Thread saved' if job.status == 'accepted' else 'Review cancelled'
        save_thread_artifacts(job.state, job.folder)
    except asyncio.CancelledError:
        if job.status in ('running', 'revising'):
            job.elapsed += time.monotonic() - job.started
        job.status, job.stage = 'paused', 'Paused — resume from the last checkpoint'
    except Exception as error:
        if job.status in ('running', 'revising'):
            job.elapsed += time.monotonic() - job.started
        job.status, job.stage = 'error', 'Run needs attention'
        job.error = f'{type(error).__name__}: {error}'
        job.event(job.error, 'error')
    finally:
        job.persist()


async def index(request):
    return FileResponse(STATIC / 'index.html')


async def config(request):
    defaults = Settings(model=os.getenv('OPENAI_CHAT_MODEL') or 'axa-local',
                        endpoint=os.getenv('OPENAI_BASE_URL') or 'http://localhost:11434/v1',
                        embedding_model=os.getenv('OPENAI_EMBEDDING_MODEL') or 'embeddinggemma')
    return JSONResponse({'defaults': defaults.model_dump(), 'library': [
        {'id': name, 'title': name.replace('-', ' '), 'files': len(paths)}
        for name, paths in library_cases().items()]})


async def runs(request):
    if request.method == 'GET':
        ids = set(JOBS)
        if RUNS.exists():
            ids.update(p.parent.name for p in RUNS.glob('*/run.json'))
        items = [get_job(run_id).snapshot() for run_id in ids]
        return JSONResponse(sorted([{'id': i['id'], 'title': i['title'], 'status': i['status'],
                                     'created': i['created'], 'demo': i['demo']} for i in items],
                                   key=lambda i: i['created'], reverse=True))
    # Limit the complete multipart body, including files without Content-Length.
    # The middleware below enforces this before the multipart parser runs.
    async with request.form(max_files=30, max_fields=5, max_part_size=64 * 1024) as form:
        try:
            settings = Settings.model_validate_json(form.get('settings', '{}'))
            roles = json.loads(form.get('roles', '[]'))
        except (ValidationError, ValueError, TypeError) as error:
            raise HTTPException(422, str(error))
        library = form.get('library', '')
        uploads = form.getlist('files')
        sources = library_cases().get(library, []) if library else []
        if library and not sources:
            raise HTTPException(400, 'This library paper is unavailable.')
        if not sources and not uploads:
            raise HTTPException(400, 'Choose a paper or add files first.')
        if not isinstance(roles, list) or len(roles) != len(uploads) or any(r not in ('paper', 'supplementary') for r in roles):
            raise HTTPException(400, 'Every upload needs a paper or supplementary role.')
        if not sources and 'paper' not in roles:
            raise HTTPException(400, 'Mark at least one file as the main paper.')
        for upload in uploads:
            if not hasattr(upload, 'filename') or Path(upload.filename or '').suffix.lower() not in SUPPORTED:
                raise HTTPException(400, 'Supported: PDF, TXT, MD, DOCX, and HTML.')
        job = Job(uuid4().hex, settings, library or Path(uploads[0].filename.replace('\\', '/')).stem)
        job.folder.mkdir(parents=True)
        for i, (upload, role) in enumerate(zip(uploads, roles)):
            filename = re.sub(r'[^\w. -]', '_', (upload.filename or 'document').replace('\\', '/').split('/')[-1])
            path = job.folder / 'uploads' / role / f'{i:02d}-{filename[:150]}'
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as stream:
                while block := await upload.read(1024 * 1024):
                    stream.write(block)
            sources.append(path.resolve())
    initial = {'fps': sources, 'chunks': [], 'retrieved_chunks': [], 'chunk_size': settings.chunk_size,
               'overlap': settings.overlap, 'startidx': {'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
               'max_iterations': settings.iterations, 'max_revisions': settings.max_revisions,
               'max_critic_iterations': settings.critic_iterations, 'critic_target_score': settings.critic_target,
               'manual_review': settings.manual_review, 'min_posts': 5, 'max_posts': 10,
               'target_posts': settings.target_posts, 'task_prompt': settings.instructions, 'current_thread': ''}
    JOBS[job.id] = job
    job.state = initial
    job.persist()
    job.task = asyncio.create_task(execute(job, initial))
    return JSONResponse({'id': job.id}, status_code=201)


async def detail(request):
    return JSONResponse(get_job(request.path_params['run_id']).snapshot())


async def action(request):
    job = get_job(request.path_params['run_id'])
    if job.demo:
        raise HTTPException(409, 'This is a read-only saved example. Start a new run to revise it.')
    try:
        data = await request.json()
    except ValueError:
        raise HTTPException(400, 'Send a JSON review action.')
    if not isinstance(data, dict):
        raise HTTPException(400, 'Send a JSON review action.')
    command = data.get('action')
    if command == 'memory':
        if job.status != 'awaiting_memory' or job.queue.full():
            raise HTTPException(409, 'No preference approval is pending for this run.')
        choices = data.get('choices')
        try:
            validate_preference_choices(job.state.get('preference_proposals', []), choices)
        except ValueError as error:
            raise HTTPException(400, str(error))
        job.queue.put_nowait({'choices': choices})
        job.status, job.stage = 'running', 'Saving your preference choices'
        job.started = time.monotonic()
        return JSONResponse(job.snapshot())
    if command == 'pause':
        if job.task and not job.task.done():
            job.task.cancel()
            await job.task
        return JSONResponse(job.snapshot())
    if command == 'resume':
        if job.status not in ('paused', 'error'):
            raise HTTPException(409, 'This run is not paused or failed.')
        if not (job.folder / 'checkpoint.sqlite').exists():
            raise HTTPException(409, 'No checkpoint exists; start a new run.')
        job.status, job.stage = 'running', 'Resuming checkpoint'
        job.queue = asyncio.Queue(maxsize=1)
        job.task = asyncio.create_task(execute(job))
        return JSONResponse(job.snapshot())
    if command not in ('accept', 'revise', 'cancel'):
        raise HTTPException(400, 'Unknown action.')
    if job.status != 'awaiting_review' or job.queue.full():
        raise HTTPException(409, 'Wait for the next review before submitting another action.')
    feedback = str(data.get('feedback', '')).strip()
    if command == 'revise':
        if not feedback or len(feedback) > 6000:
            raise HTTPException(400, 'Enter revision feedback (up to 6,000 characters).')
        if job.state.get('revision_count', 0) >= job.settings.max_revisions:
            raise HTTPException(409, 'Revision limit reached. Accept the current draft or start a new run.')
        job.comments.append({'text': feedback, 'time': datetime.now(timezone.utc).isoformat()})
    job.queue.put_nowait({'action': command, 'feedback': feedback})
    job.status = 'revising' if command == 'revise' else 'running'
    job.started = time.monotonic()
    return JSONResponse(job.snapshot())


async def download(request):
    job = get_job(request.path_params['run_id'])
    if not job.state.get('human_approved') and job.status != 'accepted' and not job.demo:
        raise HTTPException(409, 'Accept and save the thread before downloading it.')
    text = '\n\n'.join(p['text'] for p in number_posts(job.state.get('thread_posts', [])))
    return Response(text + '\n', media_type='text/markdown',
                    headers={'Content-Disposition': 'attachment; filename="axa-thread.md"'})


async def demo(request):
    path = STATIC / 'sample.json'
    job = Job(uuid4().hex, Settings(), 'PEPTIC', demo=True)
    job.state = json.loads(path.read_text(encoding='utf-8'))
    job.status, job.stage = 'example', 'Saved example · read-only'
    job.event('Saved PEPTIC output for exploring the interface. No model calls made.')
    JOBS[job.id] = job
    return JSONResponse({'id': job.id}, status_code=201)


async def preferences(request):
    """Manage only approved preferences in the configured local store."""
    try:
        if request.method == 'GET':
            return JSONResponse({'preferences': list_preferences(MEMORY_PATH)})
        try:
            data = await request.json()
        except ValueError:
            raise HTTPException(400, 'Send a JSON preference edit or deletion.')
        if not isinstance(data, dict) or data.get('action') not in ('edit', 'delete'):
            raise HTTPException(400, 'Choose edit or delete.')
        preference_id = data.get('id')
        if not isinstance(preference_id, str) or not any(p['id'] == preference_id for p in list_preferences(MEMORY_PATH)):
            raise HTTPException(404, 'Saved preference was not found.')
        text = data.get('preference') if data['action'] == 'edit' else None
        if data['action'] == 'edit' and (not isinstance(text, str) or not 1 <= len(text.strip()) <= 300):
            raise HTTPException(400, 'Preference must contain 1–300 characters.')
        change_preference(MEMORY_PATH, preference_id, text)
        return JSONResponse({'preferences': list_preferences(MEMORY_PATH)})
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(409, f'Preference store could not be updated/read: {error}')


@asynccontextmanager
async def lifespan(app):
    yield
    tasks = [job.task for job in JOBS.values() if job.task and not job.task.done()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def http_error(request, error):
    return JSONResponse({'error': str(error.detail)}, status_code=error.status_code)


class LocalRequests(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        origin = request.headers.get('origin')
        if origin and origin != f'{request.url.scheme}://{request.headers.get("host")}':
            return JSONResponse({'error': 'Open AXA directly on its local address.'}, status_code=403)
        # Cross-site GETs must not expose paper evidence, either.
        if request.headers.get('sec-fetch-site') == 'cross-site':
            return JSONResponse({'error': 'Cross-site access is disabled.'}, status_code=403)
        if request.method == 'POST' and request.url.path == '/api/runs':
            body = bytearray()
            async for block in request.stream():
                body.extend(block)
                if len(body) > MAX_UPLOAD:
                    return JSONResponse({'error': 'Upload limit is 64 MB per run.'}, status_code=413)
            # Starlette's wrapped Request replays a cached body for the downstream parser.
            request._body = bytes(body)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        response.headers['Cache-Control'] = 'no-store'
        return response


app = Starlette(routes=[Route('/', index), Route('/api/config', config),
    Route('/api/preferences', preferences, methods=['GET', 'POST']),
    Route('/api/runs', runs, methods=['GET', 'POST']), Route('/api/demo', demo, methods=['POST']),
    Route('/api/runs/{run_id}', detail), Route('/api/runs/{run_id}/action', action, methods=['POST']),
    Route('/api/runs/{run_id}/download', download), Mount('/static', StaticFiles(directory=STATIC), name='static')],
    lifespan=lifespan, exception_handlers={HTTPException: http_error})
app.add_middleware(LocalRequests)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]'])


if __name__ == '__main__':
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host='127.0.0.1', port=args.port)
