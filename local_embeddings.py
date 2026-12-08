"""
local_embeddings.py
===================
Local (ONNX) embeddings via fastembed — no API key required.

Exposes adapters for the two interfaces used in this project:
  - FastLangChainEmbeddings : langchain_core.embeddings.Embeddings (RAG agent)
  - FastDeepEvalEmbeddings  : deepeval DeepEvalBaseEmbeddingModel (Synthesizer)
"""

from typing import List

from langchain_core.embeddings import Embeddings
from deepeval.models.base_model import DeepEvalBaseEmbeddingModel

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _load(model_name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


class FastLangChainEmbeddings(Embeddings):
    """LangChain embeddings backed by a local fastembed model."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self._model = _load(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return list(map(float, next(iter(self._model.query_embed(text)))))


class FastDeepEvalEmbeddings(DeepEvalBaseEmbeddingModel):
    """DeepEval embedding model backed by a local fastembed model."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        super().__init__(model_name)

    def load_model(self):
        return _load(self.name)

    def embed_text(self, text: str) -> List[float]:
        return list(map(float, next(iter(self.model.embed([text])))))

    async def a_embed_text(self, text: str) -> List[float]:
        return self.embed_text(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, v)) for v in self.model.embed(texts)]

    async def a_embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embed_texts(texts)

    def get_model_name(self) -> str:
        return self.name
