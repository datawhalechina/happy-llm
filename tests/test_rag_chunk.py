import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class ByteEncoding:
    """离线分词器，每个 UTF-8 字节是一个 token，便于检查多字节字符边界。"""

    @staticmethod
    def encode_ordinary(text):
        return text.encode("utf-8")

    @staticmethod
    def decode(tokens, errors="replace"):
        return tokens.decode("utf-8", errors=errors)


def load_read_files():
    path = Path(__file__).resolve().parents[1] / "docs/chapter7/RAG/utils.py"
    spec = importlib.util.spec_from_file_location("rag_utils", path)
    module = importlib.util.module_from_spec(spec)
    # 不下载词表，也不要求安装 PDF 或 Markdown 解析依赖。
    modules = {name: Mock() for name in ("tiktoken", "PyPDF2", "markdown", "bs4", "tqdm")}
    modules["tiktoken"].get_encoding.return_value = ByteEncoding()
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module.ReadFiles


class ChunkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = load_read_files()

    def test_overlap_is_counted_once(self):
        chunks = self.reader.get_chunk("abcdefghijkl", 6, 2)
        self.assertEqual(chunks, ["abcdef", "efghij", "ijkl"])

    def test_newlines_and_overlap(self):
        chunks = self.reader.get_chunk("abc\ndef\nghi", 6, 2)
        self.assertEqual(chunks, ["abc\n", "c\ndef\n", "f\nghi"])

    def test_no_overlap_preserves_whitespace_and_unicode(self):
        text = " 你好🌊\r\n\n" + "长行abc" * 12 + "\n "
        chunks = self.reader.get_chunk(text, 7, 0)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(0 < len(s.encode()) <= 7 for s in chunks))

    def test_overlap_uses_tokens_and_whole_characters(self):
        self.assertEqual(self.reader.get_chunk("甲乙丙丁", 6, 3), ["甲乙", "乙丙", "丙丁"])
        self.assertEqual(self.reader.get_chunk("甲乙丙丁", 6, 2), ["甲乙", "丙丁"])

    def test_overlap_leaves_room_for_new_text(self):
        self.assertEqual(self.reader.get_chunk("abcd🌊", 4, 3), ["abcd", "🌊"])

    def test_limits_and_empty_text(self):
        self.assertEqual(self.reader.get_chunk("", 1, 0), [])
        self.assertEqual(self.reader.get_chunk("ab", 1, 0), ["a", "b"])
        for limit, overlap in [(0, 0), (2, -1), (2, 2), (2, 3), (2, 0)]:
            with self.subTest(limit=limit, overlap=overlap), self.assertRaises(ValueError):
                self.reader.get_chunk("甲", limit, overlap)


if __name__ == "__main__":
    unittest.main()
