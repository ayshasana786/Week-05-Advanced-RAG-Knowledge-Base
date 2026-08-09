import re
import numpy as np
from rank_bm25 import BM25Okapi


class HybridRetriever:
    def __init__(self, documents, embeddings):
        self.documents = documents
        self.embeddings = embeddings

        self.doc_vectors = np.array(
            embeddings.embed_documents(
                [doc.page_content for doc in documents]
            )
        )

        self.doc_vectors = self._normalize(self.doc_vectors)

        tokenized = [
            self._tokenize(doc.page_content)
            for doc in documents
        ]
        self.bm25 = BM25Okapi(tokenized)

    def _tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def _normalize(self, matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return matrix / norms

    def search(self, query, top_k=8, vector_weight=0.65, keyword_weight=0.35):
        query_vector = np.array(
            self.embeddings.embed_query(query)
        ).reshape(1, -1)

        query_vector = self._normalize(query_vector)[0]

        vector_scores = self.doc_vectors @ query_vector

        keyword_scores = self.bm25.get_scores(
            self._tokenize(query)
        )

        if vector_scores.max() > vector_scores.min():
            vector_scores = (
                (vector_scores - vector_scores.min()) /
                (vector_scores.max() - vector_scores.min())
            )
        else:
            vector_scores = np.zeros_like(vector_scores)

        if keyword_scores.max() > keyword_scores.min():
            keyword_scores = (
                (keyword_scores - keyword_scores.min()) /
                (keyword_scores.max() - keyword_scores.min())
            )
        else:
            keyword_scores = np.zeros_like(keyword_scores)

        final_scores = (
            vector_weight * vector_scores +
            keyword_weight * keyword_scores
        )

        indices = np.argsort(final_scores)[::-1][:top_k]

        return [
            {
                "document": self.documents[i],
                "score": float(final_scores[i])
            }
            for i in indices
        ]
