import pickle
from pathlib import Path

import faiss
import numpy as np


VECTOR_DIR = Path(
    "data/vectorstore"
)

VECTOR_DIR.mkdir(
    parents=True,
    exist_ok=True
)

INDEX_PATH = (
    VECTOR_DIR / "index.faiss"
)

METADATA_PATH = (
    VECTOR_DIR / "metadata.pkl"
)


class VectorStore:

    def __init__(self):

        self.index = None
        self.documents = []

    # ------------------------------------------------
    # Build
    # ------------------------------------------------

    def build(
        self,
        documents,
        embeddings
    ):

        if not documents:
            return

        vectors = np.array(
            embeddings,
            dtype="float32"
        )

        # Normalize so inner product
        # behaves like cosine similarity.
        faiss.normalize_L2(
            vectors
        )

        dimension = (
            vectors.shape[1]
        )

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(
            vectors
        )

        self.documents = documents

        self.save()

    # ------------------------------------------------
    # Add
    # ------------------------------------------------

    def add(
        self,
        documents,
        embeddings
    ):

        if not documents:
            return

        vectors = np.array(
            embeddings,
            dtype="float32"
        )

        faiss.normalize_L2(
            vectors
        )

        if self.index is None:

            dimension = (
                vectors.shape[1]
            )

            self.index = faiss.IndexFlatIP(
                dimension
            )

        self.index.add(
            vectors
        )

        self.documents.extend(
            documents
        )

        self.save()

    # ------------------------------------------------
    # Search
    # ------------------------------------------------

    def search(
        self,
        query_embedding,
        k=5
    ):

        if (
            self.index is None
            or self.index.ntotal == 0
        ):
            return []

        query = np.array(
            [query_embedding],
            dtype="float32"
        )

        faiss.normalize_L2(
            query
        )

        scores, indices = (
            self.index.search(
                query,
                min(
                    k,
                    self.index.ntotal
                )
            )
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):

            if index == -1:
                continue

            document = (
                self.documents[index]
            )

            results.append({

                "text":
                    document["text"],

                "metadata":
                    document["metadata"],

                "score":
                    float(score)

            })

        return results

    # ------------------------------------------------
    # Save
    # ------------------------------------------------

    def save(self):

        faiss.write_index(
            self.index,
            str(INDEX_PATH)
        )

        with open(
            METADATA_PATH,
            "wb"
        ) as file:

            pickle.dump(
                self.documents,
                file
            )

    # ------------------------------------------------
    # Load
    # ------------------------------------------------

    def load(self):

        if not (
            INDEX_PATH.exists()
            and METADATA_PATH.exists()
        ):

            return False

        self.index = (
            faiss.read_index(
                str(INDEX_PATH)
            )
        )

        with open(
            METADATA_PATH,
            "rb"
        ) as file:

            self.documents = (
                pickle.load(file)
            )

        return True