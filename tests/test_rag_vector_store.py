import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


RAG = Path(__file__).resolve().parents[1] / "docs/chapter7/RAG"
with patch.object(sys, "path", [str(RAG), *sys.path]):
    from VectorBase import VectorStore


class VectorStoreTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = directory.name
        self.embedding = Mock()
        self.embedding.get_embedding.return_value = [1.0, 0.0]

    def round_trip(self, documents):
        store = VectorStore(documents)
        store.get_vector(self.embedding)
        store.persist(self.path)
        loaded = VectorStore()
        loaded.load_vector(self.path)
        return loaded

    def test_empty_store_round_trip(self):
        loaded = self.round_trip([])
        self.assertEqual(loaded.document, [])
        self.assertEqual(loaded.vectors, [])

    def test_empty_store_replaces_previous_vectors(self):
        previous = self.round_trip(["旧文档"])
        self.assertEqual(previous.query("问题", self.embedding), ["旧文档"])
        loaded = self.round_trip([])
        self.assertEqual(loaded.document, [])
        self.assertEqual(loaded.vectors, [])
        self.assertEqual(loaded.query("问题", self.embedding), [])


if __name__ == "__main__":
    unittest.main()
