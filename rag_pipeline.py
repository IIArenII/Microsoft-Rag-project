import json
import threading

import database
import document_loader
import embeddings
import llm
import retrieval
from foundry_local_sdk import Configuration, FoundryLocalManager

DOCUMENTS_DIR = "documents"


class RagPipeline:
    """Holds the initialized DB connection and Foundry Local clients, and answers questions.

    Shared by both the CLI (main.py) and the Streamlit UI (app_ui.py) so ingestion and
    query logic live in exactly one place.
    """

    def __init__(self):
        self.db_connection = None
        self.db_lock = threading.Lock()
        self.embed_client = None
        self.chat_client = None

    def initialize(self):
        config = Configuration(app_name="local_rag_assistant")
        FoundryLocalManager.initialize(config)

        self.db_connection = database.setup_database()
        self.embed_client = embeddings.setup_foundry()
        self.chat_client = llm.setup_llm()

    def ingest_documents(self, dir_path=DOCUMENTS_DIR):
        """Chunks every file in dir_path, embeds each chunk, and (re)stores it in SQLite."""
        chunks = document_loader.load_and_chunk_directory(dir_path)

        # Clear first, even with no chunks, so removed documents are never answered from
        database.clear_documents(self.db_connection)

        if not chunks:
            return 0

        for chunk_text, source in chunks:
            vector = embeddings.get_vector(self.embed_client, chunk_text)
            vector_str = json.dumps(vector)
            database.save_document(self.db_connection, chunk_text, vector_str, source)

        return len(chunks)

    def answer_query(self, user_question, top_k=3):
        """Translates the query, retrieves top-K chunks, and generates a cited answer.

        Returns (answer_text, matches) where matches is the list of (score, text, source)
        tuples that were used as context.
        """
        english_query = llm.translate_query_to_english(self.chat_client, user_question)

        with self.db_lock:
            matches = retrieval.retrieve_context(
                self.db_connection, self.embed_client, english_query, top_k=top_k
            )

        if not matches:
            return "Sorry, I couldn't find a document matching this question.", []

        answer = llm.generate_answer(self.chat_client, matches, user_question)
        return document_loader.strip_control_chars(answer), matches

    def close(self):
        if self.db_connection:
            self.db_connection.close()
