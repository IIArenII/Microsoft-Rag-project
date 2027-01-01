import os
import re

# Control characters (except tab and newline) can drive a terminal when text is printed.
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

def strip_control_chars(text):
    """Removes terminal control characters from untrusted text."""
    return CONTROL_CHARS.sub("", text)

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
        source = strip_control_chars(filename)

        # Only read regular files that really live in this directory (no links pointing elsewhere)
        real_dir = os.path.dirname(os.path.realpath(file_path))
        if real_dir != os.path.realpath(dir_path) or not os.path.isfile(file_path):
            print(f"[WARNING] Skipping '{source}': not a regular file inside '{dir_path}'.")
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                text = strip_control_chars(file.read())
        except UnicodeDecodeError:
            print(f"[WARNING] Skipping '{source}': not valid UTF-8 text.")
            continue

        # CHUNKING: Split the long text by double newlines (which usually means a new paragraph)
        paragraphs = text.split("\n\n")

        for para in paragraphs:
            clean_para = para.strip()

            # Only add paragraphs that have actual sentences (ignore empty lines)
            if len(clean_para) > 15:
                chunks.append((clean_para, source))

    return chunks
