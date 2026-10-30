from langgraph.graph import START, END, StateGraph
from utils.document_utils import load_document, chunk_document, get_fps
from typing import TypedDict, Annotated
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
    {'fps': get_fps()}

axa_graph = StateGraph(retrieval)
axa_graph.add_node("Get Documents", get_fps_lg)
axa_graph.add_edge(START, "Get Documents")
axa_graph.add_edge("Get Documents", END)
axa = axa_graph.compile()

