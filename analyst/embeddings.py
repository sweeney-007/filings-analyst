"""Model2Vec embeddings wrapped as a LangChain `Embeddings` class.

Model2Vec "distills" a sentence-transformer into a static lookup table, so
embedding needs only NumPy: no PyTorch, no ONNX, thousands of texts per
second on a laptop CPU. That makes it a good fit for free CPU hosting and
for Intel Macs, where newer ONNX Runtime builds aren't available.
"""

from typing import List

from langchain_core.embeddings import Embeddings


class Model2VecEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        from model2vec import StaticModel

        self.model_name = model_name
        self._model = StaticModel.from_pretrained(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._model.encode(list(texts)).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._model.encode([text])[0].tolist()
