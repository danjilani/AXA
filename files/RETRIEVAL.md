# Run retrieval through MCP

Run these commands from `agentic_project_V1/files` with the project's virtual environment active.

1. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Export one paper and its supplements into a chunk snapshot:

   ```powershell
   python AXA.py --article peptic
   ```

   Supported names: `peptic`, `vitamins`, `andromeda`. Omitting `--article` prompts for a selection. Only `paper/paper.txt` and supplementary PDFs are ingested; reference tweets are excluded. The default snapshot is `files/chunks.json`; `--output` chooses another path. Each export replaces the selected output snapshot.

3. Test BM25 over the complete LangGraph/MCP connection without credentials or API calls:

   ```powershell
   python retrieval_client.py --keyword-only --query "primary outcome mortality" --k 5
   ```

4. To enable semantic and hybrid search, copy `.env.example` to `.env` and set your actual `OPENAI_API_KEY`. Then run:

   ```powershell
   python retrieval_client.py --query "primary outcome mortality" --mode hybrid
   ```

   The server builds OpenAI embeddings at startup. Each new client invocation starts a new server and rebuilds embeddings, which incurs API usage. Keep one MCP session open for multiple graph/tool calls. Embeddings are not persisted or cached yet. Keyword-only mode makes no embedding requests.

The client starts `retrieval_server.py` automatically using the same Python interpreter, so no second terminal or port is needed. Running the server directly waits for an MCP client; it is not an interactive search prompt. Do not print to server stdout because stdio carries protocol messages; use stderr for diagnostics.

## Tools and graph integration

### Plan a query from your current thread

Without `--query`, the retrieval graph now runs:

```text
START -> Plan next query (LLM) -> Retrieve evidence (MCP) -> END
```

Set `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL` in `.env` to your credentials and a chat model supporting JSON-schema structured output. The graph makes one planning model call, receives a validated `query_text` and short `reason`, then searches the indexed paper. The CLI prints `search_text`, `query_reason`, and the evidence records.

```powershell
# Start with an empty draft and BM25 retrieval (the planner still calls the LLM).
python retrieval_client.py --keyword-only

# Plan the next search from a draft you have written/generated.
python retrieval_client.py --keyword-only --thread-file current_thread.txt

# Use hybrid retrieval after planning.
python retrieval_client.py --thread-file current_thread.txt --mode hybrid
```

`current_thread.txt` is your evolving draft, not the author-written reference thread reserved for evaluation. An empty draft is supported. `--task-file my_task.txt` supplies your overall writing instructions, and `--model MODEL_NAME` overrides `OPENAI_CHAT_MODEL`. Edit `prompts/query_planner.txt` to adjust the planner's role and evidence-selection instructions; `DEFAULT_THREAD_TASK` in `utils/query_utils.py` supplies the default writing task.

From Python, call `await retrieve(current_thread=draft_text, task_prompt=your_task)` to plan and search. An explicit positional `search_text` or CLI `--query` bypasses planning, preserving the manual search workflow. This graph performs one planning/retrieval step; drafting the next post, iterative query history, and a stopping rule are future nodes.

Query planning uses an LLM even when retrieval is `--keyword-only`. For a fully offline/manual run, supply both `--query` and `--keyword-only`. There is no extra dependency for planning: `langchain-openai` and `pydantic` are already listed. The planner has a 60-second API timeout and at most one client retry; malformed structured output stops the graph instead of issuing an empty search.

- `search_paper(query_text, k=5, mode=None)`: returns matching chunk text, IDs, file paths, document names, and source categories. The default is hybrid, or keyword when the server has `--keyword-only`. Explicit modes: `keyword`, `semantic`, `hybrid`. `k` must be between 1 and 20.
- `get_chunk(chunk_id)`: reads a known indexed chunk; unknown IDs produce MCP tool errors.

`retrieval_client.retrieve()` demonstrates async LangGraph planning and retrieval nodes invoking an adapted MCP search tool. Its `search_text` is a search phrase; the overall paper-to-thread instruction can remain constant. Keep the MCP session open for the complete graph invocation. Use `await graph.ainvoke(...)` for graphs containing async MCP nodes.

`MCPVectorDB` remains an ordinary retrieval backend; `retrieval_server.create_server()` wraps it with FastMCP. The server owns the in-memory indexes, independently of the ingestion process. Search methods on the backend return IDs, and the server resolves these into readable evidence. No model chooses tools in this demonstration yet: it is a retrieval integration to build on, not the complete agentic paper-to-thread application.

## Offline checks

```powershell
python -m pytest tests -q -p no:cacheprovider
```

These checks cover ingestion IDs, validation, incremental indexing, keyword/semantic/hybrid retrieval with deterministic test embeddings, preservation of indexes on embedding failure, and a real local MCP stdio round trip. They do not measure hosted embedding quality or generated-thread accuracy.
