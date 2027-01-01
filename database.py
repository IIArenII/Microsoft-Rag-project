import sqlite3

DB_PATH = "knowledge_base.db"

def setup_database():
    """Initializes the database and ensures the table exists."""
    # Streamlit answers each question on a new thread; RagPipeline locks access to this connection.
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cursor = conn.cursor()
    # Overwrite deleted rows so text from removed documents does not linger in the file.
    cursor.execute("PRAGMA secure_delete = ON")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text_content TEXT NOT NULL,
        embedding TEXT NOT NULL,
        source TEXT NOT NULL
    )
    """)
    conn.commit()
    return conn

def clear_documents(conn):
    """Clears all old data to prevent duplication during testing."""
    cursor = conn.cursor()
    cursor.execute("DELETE FROM documents")
    conn.commit()

def save_document(conn, text, embedding_str, source):
    """Inserts a single document chunk, its stringified vector, and its source file into the DB."""
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO documents (text_content, embedding, source) VALUES (?, ?, ?)",
        (text, embedding_str, source)
    )
    conn.commit()

def fetch_all_documents(conn):
    """Retrieves all stored documents, vectors, and their source files."""
    cursor = conn.cursor()
    cursor.execute("SELECT text_content, embedding, source FROM documents")
    return cursor.fetchall()
