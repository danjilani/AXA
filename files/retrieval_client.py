"""Run a small LangGraph that retrieves evidence through the local MCP server."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import TypedDict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import START, END, StateGraph
from dotenv import load_dotenv

from utils.query_utils import DEFAULT_THREAD_TASK, create_query_model, make_query_node
from utils.mcp_utils import model_server_environment

BASE = Path(__file__).resolve().parent


class SearchState(TypedDict):
    task_prompt: str
    current_thread: str
    search_text: str
    query_reason: str
    evidence: list[dict]


async def retrieve(search_text=None, *, chunks_path=BASE / 'chunks.json', k=5,
                   keyword_only=False, mode=None, task_prompt=DEFAULT_THREAD_TASK,
                   current_thread='', query_model=None, model_name=None):
    """Plan one search from the draft, or use an explicitly supplied search_text.

    keyword_only controls retrieval; automatic query planning still uses an LLM.
    Pass query_model for offline testing. This step does not draft or publish posts.
    """
    if search_text is not None and (not isinstance(search_text, str) or not search_text.strip()):
        raise ValueError('An explicit search_text must be a non-empty string.')
    query_node = None
    if search_text is None:
        if query_model is None:
            load_dotenv(BASE / '.env')
            query_model = create_query_model(model_name)
        query_node = make_query_node(query_model)
    args = [str(BASE / 'retrieval_server.py'), '--chunks', str(Path(chunks_path).resolve())]
    if keyword_only:
        args.append('--keyword-only')
    client = MultiServerMCPClient({
        'papers': {'command': sys.executable, 'args': args, 'transport': 'stdio',
                   'env': model_server_environment()}
    })
    # Keep one server/index alive throughout the graph invocation.
    async with client.session('papers') as session:
        tools = {tool.name: tool for tool in await load_mcp_tools(session, handle_tool_errors=False)}

        async def retrieve_evidence(state):
            arguments = {'query_text': state['search_text'], 'k': k}
            if mode is not None:
                arguments['mode'] = mode
            result = await tools['search_paper'].ainvoke(arguments)
            # MCP adapters return text content blocks; decode our tool's JSON
            # records so downstream graph nodes receive ordinary chunk dicts.
            blocks = [result] if isinstance(result, str) else result
            evidence = []
            for block in blocks:
                payload = json.loads(block if isinstance(block, str) else block['text'])
                evidence.extend(payload if isinstance(payload, list) else [payload])
            return {'evidence': evidence}

        builder = StateGraph(SearchState)
        builder.add_node('Retrieve evidence', retrieve_evidence)
        if query_node is not None:
            builder.add_node('Plan next query', query_node)
            builder.add_edge(START, 'Plan next query')
            builder.add_edge('Plan next query', 'Retrieve evidence')
        else:
            builder.add_edge(START, 'Retrieve evidence')
        builder.add_edge('Retrieve evidence', END)
        return await builder.compile().ainvoke({
            'task_prompt': task_prompt, 'current_thread': current_thread,
            'search_text': search_text or '', 'query_reason': '', 'evidence': [],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', help='Use this search directly, bypassing LLM query planning.')
    parser.add_argument('--thread-file', type=Path, help='UTF-8 file containing your current draft thread.')
    parser.add_argument('--task-file', type=Path, help='UTF-8 file overriding the default thread-writing task.')
    parser.add_argument('--model', help='Chat model for query planning; otherwise use OPENAI_CHAT_MODEL.')
    parser.add_argument('--chunks', type=Path, default=BASE / 'chunks.json')
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--keyword-only', action='store_true')
    parser.add_argument('--mode', choices=['keyword', 'semantic', 'hybrid'])
    args = parser.parse_args()
    current_thread = args.thread_file.read_text(encoding='utf-8') if args.thread_file else ''
    task_prompt = args.task_file.read_text(encoding='utf-8') if args.task_file else DEFAULT_THREAD_TASK
    result = asyncio.run(retrieve(args.query, chunks_path=args.chunks, k=args.k,
                                  keyword_only=args.keyword_only, mode=args.mode,
                                  current_thread=current_thread, task_prompt=task_prompt,
                                  model_name=args.model))
    print(json.dumps({key: result[key] for key in ('search_text', 'query_reason', 'evidence')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
