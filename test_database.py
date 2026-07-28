import sqlite3
import json
import numpy as np

# Connect to SQLite database (It will create 'knowledge_base.db' file automatically if it doesn't exist)
db_path = "knowledge_base.db"
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

print("1. Creating the database table...")
# Create a table to store our documents and their mathematical vector signatures
cursor.execute("""
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text_content TEXT NOT NULL,
    embedding TEXT NOT NULL
)
""")
conn.commit()

print("2. Simulating data insertion...")
# Let's take a sample sentence and a dummy 1024-dimension vector to test saving
sample_text = "The Microsoft Foundry summer camp registration deadline is next Friday."

# Creating a mock 1024 vector using numpy just for testing the database capacity
mock_vector = np.random.rand(1024).tolist() 

# Convert the Python list of numbers into a text string so SQLite can store it safely
vector_as_string = json.dumps(mock_vector)

# Insert the data into our table
cursor.execute(
    "INSERT INTO documents (text_content, embedding) VALUES (?, ?)",
    (sample_text, vector_as_string)
)
conn.commit()
print("-> Successfully saved the text and its 1024-number vector to SQLite!")

print("\n3. Retrieving data back from the database...")
# Let's query the database to make sure it saved correctly
cursor.execute("SELECT id, text_content, embedding FROM documents")
row = cursor.fetchone()

if row:
    retrieved_id = row[0]
    retrieved_text = row[1]
    # Convert the text string back into a real Python list of numbers
    retrieved_vector = json.loads(row[2])
    
    print(f"-> Row ID: {retrieved_id}")
    print(f"-> Retrieved Text: '{retrieved_text}'")
    print(f"-> Verified Vector Size: It contains {len(retrieved_vector)} numbers.")

# Close the database connection safely
conn.close()
print("\nDatabase operations completed successfully!")