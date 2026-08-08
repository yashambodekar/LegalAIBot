from pathlib import Path

from .downloader import (
    download_pdf
)

from .pdf_parser import (
    parse_pdf
)

from .jina_embeddings import (
    JinaEmbeddings
)

from .vector_store import (
    VectorStore
)


class LegalRAG:

    def __init__(self):

        self.embeddings = (
            JinaEmbeddings()
        )

        self.vector_store = (
            VectorStore()
        )

        self.vector_store.load()

    # ==================================================
    # INGEST
    # ==================================================

    def ingest_sources(
        self,
        sources
    ):

        documents = []

        for source in sources:

            url = source.get(
                "url",
                ""
            )

            # ------------------------------------------
            # V1: PDF only
            # ------------------------------------------

            if not url.lower().endswith(
                ".pdf"
            ):

                continue

            pdf_path = download_pdf(
                url
            )

            if not pdf_path:
                continue

            metadata = {

                "source_url":
                    url,

                "title":
                    source.get(
                        "title",
                        ""
                    ),

                "source_type":
                    source.get(
                        "source_type",
                        ""
                    ),

                "published_date":
                    source.get(
                        "published_date"
                    ),

                "authority_score":
                    source.get(
                        "authority_score",
                        0
                    )

            }

            parsed = parse_pdf(
                pdf_path,
                metadata
            )

            documents.extend(
                parsed
            )

        if not documents:

            return 0

        texts = [
            document["text"]
            for document in documents
        ]

        embeddings = (
            self.embeddings
            .embed_documents(
                texts
            )
        )

        self.vector_store.add(
            documents,
            embeddings
        )

        return len(documents)

    # ==================================================
    # RETRIEVE
    # ==================================================

    def retrieve(
        self,
        query: str,
        k: int = 5
    ):

        # Reload in case another
        # ingestion updated the store.
        self.vector_store.load()

        query_embedding = (
            self.embeddings
            .embed_query(query)
        )

        return self.vector_store.search(
            query_embedding,
            k=k
        )