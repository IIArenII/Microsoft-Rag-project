import numpy as np
from foundry_local_sdk import Configuration, FoundryLocalManager

print("1. Initializing Foundry Local SDK...")
config = Configuration(app_name="local_rag_assistant")
FoundryLocalManager.initialize(config)
manager = FoundryLocalManager.instance

print("2. Loading the embedding model (qwen3-embedding-0.6b)...")
embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")

if not embedding_model.is_cached:
    print("\n[INFO] Embedding model not found locally. Downloading...")
    embedding_model.download()

embedding_model.load()

# Create the specific embedding client
embedding_client = embedding_model.get_embedding_client()

# Helper function to calculate Cosine Similarity between two vector arrays
def calculate_cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)

print("\n3. Generating embeddings for sample sentences...")
sentence_a = "The computer science summer camp starts on Monday."
sentence_b = "Coding lessons will begin at the beginning of next week."
sentence_c = "I love eating chocolate chip cookies for dessert."

# Generate vectors using the correct single-input method
response_a = embedding_client.generate_embedding(sentence_a)
response_b = embedding_client.generate_embedding(sentence_b)
response_c = embedding_client.generate_embedding(sentence_c)

# Safely extract the numerical float list from the OpenAI-compatible response structure
vector_a = response_a.data[0].embedding
vector_b = response_b.data[0].embedding
vector_c = response_c.data[0].embedding

print(f"-> Text converted! Sentence A is now a vector list of {len(vector_a)} numbers.")

print("\n4. Calculating semantic similarity scores (Scale: 0 to 1)...")
sim_a_b = calculate_cosine_similarity(vector_a, vector_b)
sim_a_c = calculate_cosine_similarity(vector_a, vector_c)

print(f"Similarity between (A) and (B): {sim_a_b:.4f} (Should be HIGH)")
print(f"Similarity between (A) and (C): {sim_a_c:.4f} (Should be LOW)")