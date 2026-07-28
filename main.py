from rag_pipeline import RagPipeline

if __name__ == "__main__":
    print("--- Modular Local RAG Assistant Starting ---\n")

    print("Preparing the system, database, and AI models...")
    pipeline = RagPipeline()
    pipeline.initialize()

    # ==========================================
    # 1. DOCUMENT INGESTION PHASE
    # ==========================================
    print("\nStep 1: Reading and chunking documents from 'documents/'...")
    chunk_count = pipeline.ingest_documents()

    if chunk_count == 0:
        print("[WARNING] No data found. Please add .txt files to the 'documents/' folder.")
    else:
        print(f"-> Documents successfully split into {chunk_count} chunks.")
        print("[SUCCESS] All chunks are vectorized and safely stored in the database!")

    # ==========================================
    # 2. INTERACTIVE CHAT LOOP
    # ==========================================
    print("\n==================================================")
    print("RAG Assistant is Ready! (Type 'exit' to quit)")
    print("==================================================")

    while True:
        user_question = input("\nYou: ")

        if user_question.lower() in ['exit', 'quit']:
            print("Closing assistant... Goodbye!")
            break

        if not user_question.strip():
            continue

        answer, matches = pipeline.answer_query(user_question)

        if matches:
            sources = ", ".join(sorted({source for _, _, source in matches}))
            print(f"[Debug] Retrieved context from: {sources}")

        print(f"Assistant: {answer}")

    # ==========================================
    # 3. CLEANUP PHASE
    # ==========================================
    pipeline.close()
    print("\nSystem closed safely.")
