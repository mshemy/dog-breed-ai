
import sys
from pathlib import Path

import requests
import psycopg2


OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"

DB = {
    "host": "localhost",
    "port": 5432,
    "dbname": "rag_db",
    "user": "postgres",
    "password": "postgres",
}


def get_embedding(text):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def split_words(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


def main():
    if len(sys.argv) < 2:
        print("Пример: python ingest.py machine_learning.txt")
        return

    path = Path(sys.argv[1])

    if not path.exists():
        print(f"Файл не найден: {path.resolve()}")
        return

    text = path.read_text(encoding="utf-8")
    chunks = split_words(text)

    with psycopg2.connect(**DB) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id SERIAL PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    chunk_number INTEGER NOT NULL,
                    embedding VECTOR(1024) NOT NULL
                )
            """)

            cur.execute(
                "DELETE FROM rag_chunks WHERE title = %s",
                (path.name,),
            )

            for number, chunk in enumerate(chunks, start=1):
                embedding = get_embedding(chunk)

                if len(embedding) != 1024:
                    raise ValueError(
                        f"Ожидалось 1024 значения, получено "
                        f"{len(embedding)}. Проверьте модель эмбеддингов."
                    )

                vector = "[" + ",".join(map(str, embedding)) + "]"

                cur.execute(
                    """
                    INSERT INTO rag_chunks
                        (title, content, chunk_number, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (path.name, chunk, number, vector),
                )

                print(f"Загружен фрагмент {number}/{len(chunks)}")

    print(f"Готово! Загружено фрагментов: {len(chunks)}")


if __name__ == "__main__":
    main()
