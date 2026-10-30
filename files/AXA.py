from langgraph.graph import START, END, StateGraph
from utils.document_utils import load_document, chunk_document, get_fps
from typing import Callable, TypedDict, Annotated
from operator import add
from pathlib import Path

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

def get_fps_lg(state: retrieval):
    return {'fps': get_fps()}

def chunk_documents_lg(state : retrieval):
    fps = state['fps']
    chunk_size = state['chunk_size']
    overlap = state['overlap']
    wrapped_chunks = []
    for fp in fps:

        # Load the Document Content
        document_content = load_document(fp)

        # Determine the Source Relevance & Indexing
        if "paper" in str(fp):
            source_relevance = "Main"
            startidx = state['startidx']['main_idx']
        elif "supplementary" in str(fp):
            source_relevance = "Supplementary"
            startidx = state['startidx']['supp_idx']
        else:
            source_relevance = "Miscellaneous"
            startidx = state['startidx']['misc_idx']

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
            for i, chunk in enumerate(chunks)
        ])

        # Update the start index for the next document
        if source_relevance == "Main":
            state['startidx']['main_idx'] += len(chunks)
        elif source_relevance == "Supplementary":
            state['startidx']['supp_idx'] += len(chunks)
        else:
            state['startidx']['misc_idx'] += len(chunks)

    return {'chunks': wrapped_chunks, 'startidx': state['startidx']}

axa_graph = StateGraph(retrieval)
axa_graph.add_node("Get Documents", get_fps_lg)
axa_graph.add_edge(START, "Get Documents")
axa_graph.add_node("Chunk Documents", chunk_documents_lg)
axa_graph.add_edge("Get Documents", "Chunk Documents")
axa_graph.add_edge("Chunk Documents", END)
axa = axa_graph.compile()

if __name__ == "__main__":

    initial_state = {
        "fps": [],
        "chunks": [],
        "retrieved_chunks": [],
        "chunk_size": 100,
        "overlap": 20,
        "startidx": {"main_idx": 0, "supp_idx": 0, "misc_idx": 0}
    }

    final_state = axa.invoke(initial_state)
    print("Final State:", final_state)