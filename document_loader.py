import os

def load_and_chunk_directory(dir_path):
    """Reads every text file in a directory and splits each into (chunk_text, source_filename) pairs."""

    if not os.path.isdir(dir_path):
        print(f"[ERROR] The directory '{dir_path}' was not found!")
        return []

    chunks = []
    for filename in sorted(os.listdir(dir_path)):
        if not filename.lower().endswith(".txt"):
            continue

        file_path = os.path.join(dir_path, filename)
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        # CHUNKING: Split the long text by double newlines (which usually means a new paragraph)
        paragraphs = text.split("\n\n")

        for para in paragraphs:
            clean_para = para.strip()

            # Only add paragraphs that have actual sentences (ignore empty lines)
            if len(clean_para) > 15:
                chunks.append((clean_para, filename))

    return chunks
