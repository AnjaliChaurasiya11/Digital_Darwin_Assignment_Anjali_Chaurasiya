import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

ARTICLE_ID = re.compile(r"KB-[0-9]{3,}")
SYNONYMS = {
    "kharab": "damaged", "toota": "damaged", "tuta": "damaged",
    "der": "late", "delay": "late", "nahi": "missing", "gayab": "missing",
    "galat": "wrong", "rupaye": "refund", "paise": "refund",
    "vapas": "refund", "wapas": "refund", "kab": "status",
}


def words(text: str) -> list[str]:
    cleaned = unicodedata.normalize("NFKC", text).casefold()
    return [SYNONYMS.get(term, term) for term in re.findall(r"[^\W_]+", cleaned)]


class KnowledgeBase:
    def __init__(self, directory: Path):
        self.directory = directory

    def article(self, article_id: str) -> dict | None:
        if ARTICLE_ID.fullmatch(article_id) is None:
            return None
        path = self.directory / (article_id + ".md")
        if not path.is_file():
            return None
        return {"article_id": article_id, "text": path.read_text(encoding="utf-8")[:12000]}

    def search(self, query: str) -> list[dict]:
        index = [
            article
            for path in sorted(self.directory.glob("KB-*.md"))
            if (article := self.article(path.stem)) is not None
        ]
        if not index:
            return []
        terms = [Counter(words(article["text"])) for article in index]
        average = max(1, sum(map(Counter.total, terms)) / len(terms))
        document_frequency = Counter(term for bag in terms for term in bag)
        ranked = []
        for article, bag in zip(index, terms):
            score = 0.0
            normalization = 1.2 * (0.25 + 0.75 * bag.total() / average)
            for term in set(words(query)):
                count = bag[term]
                df = document_frequency[term]
                inverse_frequency = math.log1p((len(index) - df + 0.5) / (df + 0.5))
                score += inverse_frequency * count * 2.2 / (count + normalization)
            if score:
                ranked.append({"article_id": article["article_id"], "excerpt": article["text"][:600], "score": score})
        return sorted(ranked, key=lambda entry: (-entry["score"], entry["article_id"]))[:4]
