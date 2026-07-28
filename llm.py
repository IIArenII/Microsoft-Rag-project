from foundry_local_sdk import FoundryLocalManager

def setup_llm():
    """Fetches the already initialized Foundry Local Chat client."""
    # Since it is initialized in main.py, we just grab the existing instance
    manager = FoundryLocalManager.instance

    llm_model = manager.catalog.get_model("phi-3.5-mini")

    if not llm_model.is_cached:
        print("[INFO] Downloading LLM model...")
        llm_model.download()

    llm_model.load()
    return llm_model.get_chat_client()

def generate_answer(chat_client, matches, question):
    """Generates a grounded, cited answer using the local LLM, prompt engineering, and retrieved chunks.

    `matches` is a list of (score, text, source) tuples, as returned by retrieval.retrieve_context.
    """
    system_instruction = (
        "You are a helpful and strict local AI assistant. "
        "Answer the user's question using ONLY the provided context below. "
        "Each context passage is labeled with its source file in [Source: ...] tags. "
        "When you use information from a passage, mention its source file in your answer. "
        "If the answer is not contained within the context, politely reply with: "
        "'I cannot find the answer in the provided documents.' "
        "Do not make up information or use outside knowledge."
    )

    context = "\n\n".join(
        f"[Source: {source}]\n{text}" for _, text, source in matches
    )

    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    
    response = chat_client.complete_chat(messages=messages)
    return response.choices[0].message.content

def translate_query_to_english(chat_client, user_query):
    """Translates the user query into English if it is in another language."""
    system_instruction = (
        "You are a precise translator. Translate the following user input into English. "
        "Provide ONLY the direct English translation. Do not add any greetings, explanations, or extra text."
    )
    
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_query}
    ]
    
    response = chat_client.complete_chat(messages=messages)
    return response.choices[0].message.content.strip()