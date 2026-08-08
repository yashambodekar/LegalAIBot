from .jina_embeddings import (
    JinaEmbeddings
)

from .vector_store import (
    VectorStore
)


class LegalRetriever:

    def __init__(self):

        self.embeddings = (
            JinaEmbeddings()
        )

        self.vector_store = (
            VectorStore()
        )

        self.vector_store.load()

    def retrieve(
        self,
        query: str,
        k: int = 5
    ):

        query_embedding = (
            self.embeddings
            .embed_query(query)
        )

        return self.vector_store.search(
            query_embedding,
            k=k
        )