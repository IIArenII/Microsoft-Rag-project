import json
import numpy as np
from database import fetch_all_documents
from embeddings import get_vector

def calculate_cosine_similarity(vec1, vec2):
    """Calculates the mathematical similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)

    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0

    return dot_product / (norm_vec1 * norm_vec2)

def retrieve_context(conn, embedding_client, query, top_k=2):
    """Finds and returns the top-K most relevant (score, text, source) tuples for the query."""
    # 1. Get query vector
    query_vector = get_vector(embedding_client, query)

    # 2. Fetch data from DB
    rows = fetch_all_documents(conn)

    results = []

    # 3. Calculate similarity scores
    for row in rows:
        text, embedding_str, source = row
        doc_vector = json.loads(embedding_str)

        score = calculate_cosine_similarity(query_vector, doc_vector)
        results.append((score, text, source))

    # 4. Sort and return top results
    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]
