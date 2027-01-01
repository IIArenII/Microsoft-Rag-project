"""Security regression tests. They need no Foundry Local model: run `python -m unittest test_security`."""
import contextlib
import io
import os
import tempfile
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import database
from document_loader import load_and_chunk_directory
from rag_pipeline import RagPipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
TEXT = "A harmless paragraph that is long enough."


class FakeEmbeddings:
    def generate_embedding(self, text):
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, float(len(text))])])


class FakeChat:
    def complete_chat(self, messages):
        message = SimpleNamespace(content="An answer\x1b[2J from the model")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class SecurityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.docs = os.path.join(temp.name, "docs")
        os.mkdir(self.docs)
        self.outside = os.path.join(temp.name, "outside.txt")
        self.db_path = os.path.join(temp.name, "test.db")

        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def write(self, path, data):
        with open(path, "wb") as file:
            file.write(data)

    def pipeline(self):
        pipeline = RagPipeline()
        with mock.patch.object(database, "DB_PATH", self.db_path):
            pipeline.db_connection = database.setup_database()
        self.addCleanup(pipeline.close)
        pipeline.embed_client = FakeEmbeddings()
        pipeline.chat_client = FakeChat()
        return pipeline

    def test_links_out_of_the_folder_are_skipped(self):
        self.write(self.outside, TEXT.encode())
        try:
            os.symlink(self.outside, os.path.join(self.docs, "link.txt"))
        except OSError:
            self.skipTest("symlinks are not permitted on this system")
        self.assertEqual(load_and_chunk_directory(self.docs), [])

    def test_bad_entries_do_not_stop_ingestion(self):
        os.mkdir(os.path.join(self.docs, "folder.txt"))
        self.write(os.path.join(self.docs, "binary.txt"), b"\xff\xfe" * 40)
        self.write(os.path.join(self.docs, "good.txt"), TEXT.encode())
        self.assertEqual(load_and_chunk_directory(self.docs), [(TEXT, "good.txt")])

    def test_control_characters_are_removed(self):
        self.write(os.path.join(self.docs, "a.txt"), b"\x1b]0;title\x07" + TEXT.encode())
        pipeline = self.pipeline()
        pipeline.ingest_documents(self.docs)
        answer, matches = pipeline.answer_query("question")
        self.assertNotIn("\x1b", answer + matches[0][1])

    def test_removed_documents_leave_the_database(self):
        path = os.path.join(self.docs, "a.txt")
        self.write(path, TEXT.encode())
        pipeline = self.pipeline()
        self.assertEqual(pipeline.ingest_documents(self.docs), 1)
        os.remove(path)
        self.assertEqual(pipeline.ingest_documents(self.docs), 0)
        self.assertEqual(database.fetch_all_documents(pipeline.db_connection), [])
        with open(self.db_path, "rb") as file:
            self.assertNotIn(TEXT.encode(), file.read())

    def test_questions_can_be_answered_from_other_threads(self):
        self.write(os.path.join(self.docs, "a.txt"), TEXT.encode())
        pipeline = self.pipeline()
        pipeline.ingest_documents(self.docs)
        with ThreadPoolExecutor(4) as pool:
            for _, matches in pool.map(pipeline.answer_query, ["question"] * 20):
                self.assertEqual(matches[0][1], TEXT)

    def test_streamlit_is_local_and_quiet(self):
        with open(os.path.join(ROOT, ".streamlit", "config.toml"), "rb") as file:
            config = tomllib.load(file)
        self.assertEqual(config["server"]["address"], "127.0.0.1")
        self.assertFalse(config["browser"]["gatherUsageStats"])
        self.assertEqual(config["client"]["showErrorDetails"], "none")


if __name__ == "__main__":
    unittest.main()
