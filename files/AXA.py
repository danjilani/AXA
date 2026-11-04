from langgraph.graph import START, END, StateGraph
from utils.document_utils import load_document, chunk_document, get_fps
from typing import TypedDict, Annotated
from operator import add
from pathlib import Path
import argparse
import json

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

# Graph Construction
axa_graph = StateGraph(retrieval)
axa_graph.add_node("Get Documents", get_fps_lg)
axa_graph.add_edge(START, "Get Documents")
axa_graph.add_node("Chunk Documents", chunk_documents_lg)
axa_graph.add_edge("Get Documents", "Chunk Documents")
axa_graph.add_edge("Chunk Documents", END)
axa = axa_graph.compile()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Load and chunk one paper for MCP retrieval.')
    parser.add_argument('--article', help='peptic, vitamins, or andromeda (prompts if omitted)')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'chunks.json')
    args = parser.parse_args()

    initial_state = {
        "fps": get_fps(args.article) if args.article else [],
        "chunks": [],
        "retrieved_chunks": [],
        "chunk_size": 1000,
        "overlap": 200,
        "startidx": {"main_idx": 0, "supp_idx": 0, "misc_idx": 0}
    }

    final_state = axa.invoke(initial_state)
    export_chunks(final_state['chunks'], args.output)
    print(f"Exported {len(final_state['chunks'])} chunks to {args.output}")
