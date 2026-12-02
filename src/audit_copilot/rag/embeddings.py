"""Text embeddings for the vector half of hybrid retrieval.

``TfidfEmbedder`` runs offline with no model download (tests, CI, local runs).
``AzureOpenAIEmbedder`` uses an Azure OpenAI embedding deployment in production.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class TfidfEmbedder:
    """Sparse character n-gram vectors; robust to inflections like 'invoice'/'invoices'."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.vectorizer.fit_transform(texts).toarray())

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self.vectorizer.transform([text]).toarray()[0])


class AzureOpenAIEmbedder:
    """Embeddings from an Azure OpenAI deployment (``AZURE_OPENAI_EMBEDDING_DEPLOYMENT``,
    e.g. ``text-embedding-3-small``), using the same endpoint and key as the chat model."""

    def __init__(self, *, deployment: str | None = None, client: Any | None = None) -> None:
        self.deployment = deployment or os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "")
        if client is None:
            from openai import AzureOpenAI

            from audit_copilot.llm.azure import DEFAULT_API_VERSION

            client = AzureOpenAI(
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                api_version=os.environ.get("AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION),
            )
        self.client = client

    def _embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.deployment, input=texts)
        return _normalize(np.array([d.embedding for d in resp.data], dtype=float))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]
