import hashlib
import re

try:
    from sklearn.feature_extraction.text import HashingVectorizer
except ImportError:  # pragma: no cover - exercised when sklearn is unavailable
    HashingVectorizer = None


class LocalHashingEmbedder:
    """Small offline embedder used when the SentenceTransformer model is unavailable."""

    def __init__(self, n_features: int = 384):
        self._n_features = n_features
        self._vectorizer = None

        if HashingVectorizer is not None:
            self._vectorizer = HashingVectorizer(
                n_features=n_features,
                alternate_sign=False,
                norm="l2",
            )

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _fallback_encode(self, texts):
        single_text = isinstance(texts, str)
        values = [texts] if single_text else list(texts)
        vectors = []

        for value in values:
            tokens = self._tokenize(value or "")
            vector = [0.0] * self._n_features

            for token in tokens:
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self._n_features
                vector[index] += 1.0

            norm = sum(component * component for component in vector) ** 0.5
            if norm:
                vector = [component / norm for component in vector]

            vectors.append(vector)

        if single_text:
            return vectors[0]

        return vectors

    def encode(self, texts):
        if self._vectorizer is not None:
            single_text = isinstance(texts, str)
            values = [texts] if single_text else texts
            vectors = self._vectorizer.transform(values).toarray()

            if single_text:
                return vectors[0]

            return vectors

        return self._fallback_encode(texts)
