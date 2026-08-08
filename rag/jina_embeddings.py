import os

import requests
from dotenv import load_dotenv


load_dotenv()


class JinaEmbeddings:

    def __init__(
        self,
        model="jina-embeddings-v3"
    ):

        self.api_key = os.getenv(
            "JINA_API_KEY"
        )

        if not self.api_key:
            raise ValueError(
                "JINA_API_KEY is missing "
                "from .env"
            )

        self.model = model

        self.url = (
            "https://api.jina.ai/v1/embeddings"
        )

    def _embed(
        self,
        texts: list[str],
        task: str
    ):

        response = requests.post(

            self.url,

            headers={
                "Authorization":
                    f"Bearer {self.api_key}",

                "Content-Type":
                    "application/json"
            },

            json={

                "model":
                    self.model,

                "task":
                    task,

                "input":
                    texts,

                "truncate":
                    True
            },

            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        # API returns data sorted by index,
        # but explicitly sort to be safe.
        embeddings = sorted(
            data["data"],
            key=lambda x: x["index"]
        )

        return [
            item["embedding"]
            for item in embeddings
        ]

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32
    ):

        all_embeddings = []

        for i in range(
            0,
            len(texts),
            batch_size
        ):

            batch = texts[
                i:i + batch_size
            ]

            embeddings = self._embed(
                batch,
                "retrieval.passage"
            )

            all_embeddings.extend(
                embeddings
            )

        return all_embeddings

    def embed_query(
        self,
        query: str
    ):

        embeddings = self._embed(
            [query],
            "retrieval.query"
        )

        return embeddings[0]