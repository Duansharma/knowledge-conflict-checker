"""Search methods for the Q&A agent. Each returns one row of section scores per question."""
import math
import re
from collections import Counter

import numpy as np

from .ingest import Section
from .match import embed, section_text

STOP_WORDS = set("""a about after an and any are as at be been before by can could did do does for from get had has
have how i if in into is it its just me my need of on or our should so than that the their them then there they this
to up us was we were what when where which who will with would you your""".split())


def searchable_text(s: Section) -> str:
    """Include the document title, which often names the topic the section leaves out."""
    return f"{s.doc_title}. {s.heading}. {s.text}"


def stem(word: str) -> str:
    """Cut common endings so that renew, renewal and renewing match."""
    for ending, new in (("ies", "y"), ("ing", ""), ("ers", ""), ("ed", ""), ("er", ""), ("al", ""), ("es", ""),
                        ("s", ""), ("e", "")):
        if word.endswith(ending) and not word.endswith("ss") and len(word) - len(ending) >= 3:
            return word[:-len(ending)] + new
    return word


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [stem(w) for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text) if w not in STOP_WORDS]


def keyword_scores(questions: list[str], sections: list[Section], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25: rare shared words count more, and long sections get no unfair advantage."""
    docs = [Counter(tokenize(searchable_text(s))) for s in sections]
    lengths = np.array([sum(d.values()) for d in docs])
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    found_in = Counter(word for d in docs for word in d)

    scores = np.zeros((len(questions), len(sections)))
    for row, question in zip(scores, questions):
        for word in set(tokenize(question)) & found_in.keys():
            n = found_in[word]
            count = np.array([d[word] for d in docs])
            row += math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) * count * (k1 + 1) / (count + norm)
    return scores


def vector_scores(questions: list[str], sections: list[Section], backend: str = "spacy") -> np.ndarray:
    """Cosine similarity between embeddings, so different words with close meanings can match."""
    corpus = [searchable_text(s) for s in sections]
    return embed(questions, backend, corpus) @ embed(corpus, backend).T


def basic_scores(questions: list[str], sections: list[Section], backend: str = "spacy") -> np.ndarray:
    """The original search: embeddings of the heading and text, without the title."""
    corpus = [section_text(s) for s in sections]
    return embed(questions, backend, corpus) @ embed(corpus, backend).T


def combine(*score_tables: np.ndarray) -> np.ndarray:
    """Average several searches, scaling each row so its best section scores 1."""
    return sum(t / np.maximum(t.max(axis=1, keepdims=True), 1e-9) for t in score_tables) / len(score_tables)


def hybrid_scores(questions: list[str], sections: list[Section], backend: str = "spacy") -> np.ndarray:
    """Keyword and vector search with equal weight."""
    return combine(keyword_scores(questions, sections), vector_scores(questions, sections, backend))


SEARCHES = {
    "hybrid": hybrid_scores,
    "keyword": lambda questions, sections, backend: keyword_scores(questions, sections),
    "vector": vector_scores,
    "basic": basic_scores,
}
