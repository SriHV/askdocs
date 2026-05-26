"""Thin wrapper around the OpenAI embeddings endpoint.

The rest of the app only ever sees ``embed_texts`` / ``embed_query`` returning
plain lists of floats, so the vector store and tests never need the OpenAI SDK.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from .config import Settings

# Batch size keeps individual requests well under the embedding API token limit.
_BATCH = 128
# A small pool keeps latency low for large documents without hammering the API.
_MAX_WORKERS = 4


class Embedder:
    def __init__(self, settings: Settings):
        self._model = settings.embedding_model
        self._client = OpenAI(api_key=settings.openai_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts (e.g. document chunks), batching and parallelising."""
        if not texts:
            return []
        batches = [texts[i : i + _BATCH] for i in range(0, len(texts), _BATCH)]
        if len(batches) == 1:
            return self._embed_batch(batches[0])
        with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(batches))) as pool:
            results = list(pool.map(self._embed_batch, batches))
        return [vec for batch in results for vec in batch]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        resp = self._client.embeddings.create(model=self._model, input=[text])
        return resp.data[0].embedding

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self._model, input=batch)
        # The API returns results in input order, but sort defensively.
        ordered = sorted(resp.data, key=lambda d: d.index)
        return [item.embedding for item in ordered]
