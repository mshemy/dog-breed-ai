import os
import sys
import psycopg
import requests

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

DB_CONFIG = dict(
    host="localhost",
    port=5432,
    dbname="rag_db",
    user="postgres",
    password="postgres",
)


def get_embedding(text: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text,
        },
        timeout=120,
    )

    if response.status_code != 200:
        print("OLLAMA STATUS:", response.status_code)
        print("OLLAMA RESPONSE:", response.text)
        response.raise_for_status()

    return response.json()["embedding"]


def chunk_text(text: str, chunk_size=800, overlap=200):
    """
    Разбиение текста по словам с контролем длины в символах.
    Жесткая защита от бесконечного цикла.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size")

    words = text.split()
    if not words:
        return

    chunk_number = 0
    i = 0
    n = len(words)

    while i < n:
        current_chunk_words = []
        current_len = 0

        # Собираем слова в чанк, пока не достигнем лимита символов
        while i < n:
            word = words[i]
            # +1 на пробел, если это не первое слово в чанке
            add_len = len(word) + (1 if current_chunk_words else 0)

            if current_len + add_len > chunk_size and current_chunk_words:
                break

            current_chunk_words.append(word)
            current_len += add_len
            i += 1

        # Если даже одно слово больше chunk_size (редко), берем его целиком
        if not current_chunk_words:
            current_chunk_words.append(words[i])
            i += 1

        # Сохраняем чанк
        chunk = ' '.join(current_chunk_words)
        yield chunk_number, chunk
        chunk_number += 1

        # Вычисляем откат для overlap (идем с конца чанка назад)
        overlap_len = 0
        overlap_count = 0
        for j in range(len(current_chunk_words) - 1, -1, -1):
            w_len = len(current_chunk_words[j]) + 1
            if overlap_len + w_len > overlap:
                break
            overlap_len += w_len
            overlap_count += 1

        # Вычисляем следующую позицию
        start_of_current_chunk = i - len(current_chunk_words)
        next_i = i - overlap_count

        # ЖЕСТКАЯ ЗАЩИТА ОТ БЕСКОНЕЧНОГО ЦИКЛА:
        # Следующая позиция должна быть строго больше начала текущего чанка
        if next_i <= start_of_current_chunk:
            i = start_of_current_chunk + 1
        else:
            i = next_i
            
def clear_document(title: str):
    with psycopg.connect(host="127.0.0.1", port=5432, dbname="rag_db", user="postgres", password="postgres") as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE title = %s", (title,))


def index_document(title: str, content: str, chunk_size=800, overlap=200):
    clear_document(title)

    chunks = list(chunk_text(content, chunk_size, overlap))

    with psycopg.connect(host="127.0.0.1", port=5432, dbname="rag_db", user="postgres", password="postgres") as conn:
        with conn.cursor() as cur:
            for chunk_number, chunk in chunks:
                embedding = get_embedding(chunk)
                embedding_str = "[" + ",".join(map(str, embedding)) + "]"

                cur.execute(
                    """
                    INSERT INTO documents
                        (title, content, chunk_number, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (title, chunk, chunk_number, embedding_str),
                )

    print(f"Документ: {title}")
    print(f"Количество чанков: {len(chunks)}")
    print(f"chunk_size={chunk_size}, overlap={overlap}")


def read_text_file(filename: str):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Использование:\n"
            "python create_rag_lab.py document.txt [chunk_size] [overlap]\n\n"
            "Пример:\n"
            "python create_rag_lab.py lecture.txt 800 200"
        )
        sys.exit(1)

    filename = sys.argv[1]
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    if not os.path.exists(filename):
        raise FileNotFoundError(filename)

    text = read_text_file(filename)
    index_document(
        title=os.path.basename(filename),
        content=text,
        chunk_size=chunk_size,
        overlap=overlap,
    )
