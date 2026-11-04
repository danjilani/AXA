from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.embeddings import Embeddings
import os

def metachunk_to_document(metachunk):
    """Convert a metachunk dictionary to a Document object."""
    return Document(
        page_content=metachunk['chunk_text'],
        metadata={
            'fp': str(metachunk['fp']),
            'document_name': metachunk['document_name'],
            'source_relevance': metachunk['source_relevance'],
            'chunk_id': metachunk['chunk_id']
        }
    )

class MCPVectorDB:
    """Retrieval backend. An MCP server exposes this class through tool functions.

    Embeddings are initialized only when indexing. Disable semantic search for
    credential-free BM25 use, or inject embeddings for offline tests.
    """

    def __init__(self, embeddings: Embeddings | None = None, *, enable_semantic=True):
        self.enable_semantic = enable_semantic
        self.embeddings = embeddings
        self.vector_store = None
        self.keyword_searcher = None
        self._documents = {}

    def add_metachunks(self, metachunks):
        """Update both indexes together; identical repeated chunks are ignored.

        Existing IDs cannot be reused for different content. A failed embedding
        request leaves the previous indexes intact. New batches rebuild indexes,
        so combine batches where possible to avoid repeating embedding requests.
        """
        documents = list(map(metachunk_to_document, metachunks))
        if not documents:
            raise ValueError('Cannot index an empty collection of chunks.')
        merged = self._documents.copy()
        for doc in documents:
            chunk_id = doc.metadata['chunk_id']
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError('Every chunk must have a non-empty string chunk_id.')
            if not doc.page_content.strip():
                raise ValueError(f'Chunk {chunk_id} has no text.')
            if chunk_id in merged and merged[chunk_id] != doc:
                raise ValueError(f'Conflicting duplicate chunk ID: {chunk_id}')
            merged[chunk_id] = doc
        if merged == self._documents:
            return

        all_documents = list(merged.values())
        keyword_searcher = BM25Retriever.from_documents(
            all_documents, preprocess_func=bm25_tokens
        )
        vector_store = None
        if self.enable_semantic:
            embeddings = self.embeddings
            if embeddings is None:
                # Local OpenAI-compatible embedding servers expect strings, not
                # OpenAI tokenizer IDs. Keep chat and embedding model names separate.
                embeddings = OpenAIEmbeddings(
                    model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
                    check_embedding_ctx_length=False,
                    chunk_size=16,
                )
            vector_store = InMemoryVectorStore(embeddings)
            vector_store.add_documents(all_documents, ids=list(merged))
            self.embeddings = embeddings
        self._documents = merged
        self.keyword_searcher = keyword_searcher
        self.vector_store = vector_store

    def semantic_search(self, query_text, k=5):
        """Query the vector store and return the top k relevant metachunks."""

        self._validate_query(query_text)
        self._validate_k(k)
        self._require_index(semantic=True)
        
        results = self.vector_store.similarity_search(query_text, k=k)
        return [doc.metadata['chunk_id'] for doc in results]
    

    def keyword_search(self, query_text, k=5):
        """Perform a keyword search on the vector store and return the top k relevant metachunks."""

        self._validate_query(query_text)
        self._validate_k(k)
        self._require_index()

        retriever = self.keyword_searcher.model_copy(update={'k': k})
        results = retriever.invoke(query_text)
        return [doc.metadata['chunk_id'] for doc in results]

    def hybrid_search(self, query_text, k=5):
        """Perform a hybrid search (semantic + keyword) and return the top k relevant metachunks."""

        self._validate_query(query_text)
        self._validate_k(k)
        self._require_index(semantic=True)
        
        semantic = self.vector_store.as_retriever(search_kwargs={"k": k})
        keyword = self.keyword_searcher.model_copy(update={'k': k})
        ensemble = EnsembleRetriever(
            retrievers=[semantic, keyword],
            weights=[0.5, 0.5],
            id_key="chunk_id",
        )
        combined_results = ensemble.invoke(query_text)
        return [doc.metadata["chunk_id"] for doc in combined_results[:k]]

    def get_chunk(self, chunk_id):
        """Return JSON-compatible text and metadata for a known chunk."""
        self._require_index()
        if chunk_id not in self._documents:
            raise ValueError(f'Unknown chunk ID: {chunk_id}')
        doc = self._documents[chunk_id]
        return {**doc.metadata, 'chunk_text': doc.page_content}

    def _require_index(self, *, semantic=False):
        if not self._documents:
            raise ValueError('No chunks indexed. Call add_metachunks first.')
        if semantic and self.vector_store is None:
            raise ValueError('Semantic search is disabled; use keyword search.')

    def _validate_query(self, query_text):
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("Query text must be a non-empty string.")

    def _validate_k(self, k):
        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer.")


def bm25_tokens(text):
    """Use the same case-insensitive tokenization for documents and queries."""
    return text.casefold().split()
