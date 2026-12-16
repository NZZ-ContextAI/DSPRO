import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embed import clear_bm25_cache  # noqa: E402
from retrieval import load_documents  # noqa: E402


class Collection:
    id = "abc"

    def __init__(self, docs):
        self.docs, self.reads = docs, 0

    def count(self):
        return len(self.docs)

    def get(self, limit, offset, include):
        self.reads += 1
        part = self.docs[offset:offset + limit]
        return {"documents": part, "metadatas": [{"article_id": d} for d in part]}


def test_second_start_reads_the_file(tmp_path):
    c = Collection(["a", "b", "c"])
    first = load_documents(c, batch_size=2, cache_dir=tmp_path)
    assert first[0] == ["a", "b", "c"] and c.reads == 2
    assert load_documents(c, batch_size=2, cache_dir=tmp_path) == first and c.reads == 2


def test_changed_size_cleared_or_broken_cache_is_rebuilt(tmp_path):
    c = Collection(["a"])
    load_documents(c, cache_dir=tmp_path)
    c.docs = ["a", "b"]
    assert load_documents(c, cache_dir=tmp_path)[0] == ["a", "b"]
    c.docs = ["x", "y"]
    clear_bm25_cache(c, tmp_path)
    assert load_documents(c, cache_dir=tmp_path)[0] == ["x", "y"]
    for f in tmp_path.glob("*.pkl"):
        f.write_bytes(b"")
    assert load_documents(c, cache_dir=tmp_path)[0] == ["x", "y"]
