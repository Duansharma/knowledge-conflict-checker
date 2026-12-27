"""Find pairs of sections, from different documents, that cover the same topic."""
import numpy as np

from .ingest import Section


def embed(texts: list[str], backend: str) -> np.ndarray:
    """Return one unit length vector per text."""
    if backend == "tfidf":  # word overlap only, no model needed
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectors = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts).toarray()
    elif backend == "spacy":  # word embeddings, averaged without stop words
        import spacy
        nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer"])
        vectors = np.array([
            np.mean([t.vector for t in doc if t.has_vector and not t.is_stop and not t.is_punct]
                    or [np.zeros(nlp.vocab.vectors_length)], axis=0)
            for doc in nlp.pipe(texts)
        ])
        vectors = vectors - vectors.mean(axis=0)  # remove what every section shares
    elif backend == "minilm":  # sentence embeddings
        from sentence_transformers import SentenceTransformer
        vectors = SentenceTransformer("all-MiniLM-L6-v2").encode(texts)
    else:
        raise ValueError(f"Unknown embedding backend: {backend}")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def find_pairs(sections: list[Section], backend: str = "spacy", top_k: int = 3):
    """Pair each section with its top_k closest sections from other documents.

    Returns (section, section, similarity) tuples, most similar first.
    """
    vectors = embed([f"{s.heading}. {s.text}" for s in sections], backend)
    scores = vectors @ vectors.T
    docs = np.array([s.doc_id for s in sections])
    scores[docs[:, None] == docs[None, :]] = -np.inf

    pairs = {}
    for i, row in enumerate(scores):
        for j in np.argsort(-row)[:top_k]:
            if np.isfinite(row[j]):
                pairs[tuple(sorted((i, int(j))))] = float(row[j])
    return [(sections[i], sections[j], score)
            for (i, j), score in sorted(pairs.items(), key=lambda kv: -kv[1])]
