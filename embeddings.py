from foundry_local_sdk import FoundryLocalManager

def setup_foundry():
    """Fetches the already initialized Foundry Local Embedding client."""
    # Since it is initialized in main.py, we just grab the existing instance
    manager = FoundryLocalManager.instance

    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")

    if not embedding_model.is_cached:
        print("[INFO] Downloading embedding model...")
        embedding_model.download()

    embedding_model.load()
    return embedding_model.get_embedding_client()

def get_vector(embedding_client, text):
    """Generates an embedding vector for a given text input."""
    response = embedding_client.generate_embedding(text)
    return response.data[0].embedding