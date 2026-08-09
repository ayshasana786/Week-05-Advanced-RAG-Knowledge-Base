import os
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self):
        model_name = os.getenv(
            "RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, top_k=4):
        if not candidates:
            return []

        pairs = [
            (query, item["document"].page_content)
            for item in candidates
        ]

        scores = self.model.predict(pairs)

        results = []
        for item, score in zip(candidates, scores):
            results.append({
                "document": item["document"],
                "score": float(score)
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
