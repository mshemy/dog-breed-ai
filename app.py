print(" ШАГ 1: Начало импортов...")
import os
import json
import time
import sqlite3
import requests
import asyncio
import traceback
import uuid
import numpy as np
import cv2
from collections import Counter
import edge_tts
from faster_whisper import WhisperModel
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import psycopg
from ultralytics import YOLO

print(" ШАГ 2: Импортируем faster_whisper...")
print(" ШАГ 3: Импортируем FastAPI, psycopg и YOLO...")

print(" ШАГ 4: Настройка кодировки...")
os.environ['PGCLIENTENCODING'] = 'UTF8'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')
os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title='My Custom RAG Interface')

OLLAMA_URL = 'http://localhost:11434'
EMBED_MODEL = 'nomic-embed-text' 
CHAT_MODEL = 'ministral-3:3b'

DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 5432,
    'dbname': 'rag_db',
    'user': 'postgres',
    'password': 'postgres',
}
TABLE = 'documents'

print(' ШАГ 5: Проверка подключения к БД...')
def db_connect():
    return psycopg.connect(
        host=DB_CONFIG['host'],
        port=DB_CONFIG['port'],
        dbname=DB_CONFIG['dbname'],
        user=DB_CONFIG['user'],
        password=DB_CONFIG['password']
    )

try:
    conn = db_connect()
    conn.close()
    print(" База данных подключена успешно!")
except Exception as e:
    print(f" ОШИБКА БД: {e}")

print(" ШАГ 6: Инициализация модели Whisper...")
try:
    whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    print(" Модель Whisper успешно загружена и готова!")
except Exception as e:
    print(f"❌ ОШИБКА WHISPER: {e}")

print(" ШАГ 7: Загрузка модели YOLO...")
yolo_model = YOLO('yolov8n.pt')
print(" Модель YOLO готова!")

# ================= ФУНКЦИИ RAG =================
def get_embedding(text):
    response = requests.post(
        f'{OLLAMA_URL}/api/embeddings',
        json={'model': EMBED_MODEL, 'prompt': text},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()['embedding']

def search_documents(question, top_k=4):
    embedding = get_embedding(question)
    vector_str = '[' + ','.join(map(str, embedding)) + ']'
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f'SELECT title, content, embedding <=> %s::vector AS distance FROM {TABLE} ORDER BY embedding <=> %s::vector LIMIT %s',
                (vector_str, vector_str, top_k),
            )
            return cur.fetchall()

def generate_answer(question, passages):
    if not passages:
        return 'В базе не найдено подходящих фрагментов.'
    context = '\n\n'.join(f'Document: {title}\nFragment: {content}' for title, content, dist in passages)
    prompt = f'You are a RAG assistant. Answer ONLY based on the provided context.\nIf the answer is not in the context, say exactly: No answer found in the provided context.\nDo not invent facts.\n\nContext:\n{context}\n\nQuestion: {question}'
    response = requests.post(
        f'{OLLAMA_URL}/api/chat',
        json={'model': CHAT_MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'stream': False},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()['message']['content']

# ================= НАСТРОЙКА ИНТЕРФЕЙСА =================
with open(os.path.join(BASE_DIR, 'interface.html'), 'r', encoding='utf-8') as f:
    HTML_PAGE = f.read()

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4

@app.get('/', response_class=HTMLResponse)
def index():
    return HTML_PAGE

# ================= 1. ГОЛОСОВОЙ ВВОД (Whisper) =================
@app.post("/transcribe")
async def transcribe_audio(file: UploadFile):
    try:
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            buffer.write(await file.read())
        
        print(f"🎤 Получен аудиофайл: {file.filename}")
        
        segments, info = whisper_model.transcribe(
            temp_path, 
            beam_size=5,
            language="ru",
            vad_filter=True,
        )
        
        text = " ".join([segment.text for segment in segments])
        print(f" Распознано: {text}")
        
        os.remove(temp_path)
        return {"text": text.strip()}
    except Exception as e:
        print(f" Ошибка транскрипции: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ================= 2. ОЗВУЧКА (Edge TTS) =================
@app.get("/tts")
async def text_to_speech(text: str):
    try:
        voice = "ru-RU-DmitryNeural"
        output_file = os.path.join(BASE_DIR, "response.mp3")
        
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_file)
        
        return FileResponse(output_file, media_type="audio/mpeg", filename="response.mp3")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ================= 3. АНАЛИЗ ИЗОБРАЖЕНИЙ (YOLO) =================
@app.post("/analyze_image")
async def analyze_image(file: UploadFile):
    try:
        print(f"📷 Получено изображение: {file.filename}")
        contents = await file.read()
        
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Не удалось прочитать изображение.")
        
        results = yolo_model(img, conf=0.5)
        if len(results) == 0:
            raise HTTPException(status_code=500, detail="YOLO не вернул результатов")
        
        safe_filename = f"{uuid.uuid4().hex}.jpg"
        output_path = os.path.join(STATIC_DIR, f"output_{safe_filename}")
        original_path = os.path.join(STATIC_DIR, f"original_{safe_filename}")
        
        annotated = results[0].plot()
        cv2.imwrite(output_path, annotated)
        cv2.imwrite(original_path, img)
        
        boxes = results[0].boxes
        class_names = results[0].names
        detected_classes = [int(cls) for cls in boxes.cls]
        class_counts = Counter(detected_classes)
        
        translations = {
            'person': 'человек', 'car': 'машина', 'chair': 'стул',
            'table': 'стол', 'handbag': 'сумка', 'book': 'книга',
            'laptop': 'ноутбук', 'cell phone': 'телефон', 'tv': 'телевизор',
            'dog': 'собака', 'cat': 'кошка', 'bottle': 'бутылка',
            'cup': 'чашка', 'bed': 'кровать', 'sofa': 'диван',
        }
        
        descriptions = []
        for cls_id, count in class_counts.items():
            eng_name = class_names[cls_id]
            ru_name = translations.get(eng_name, eng_name)
            confs = [float(conf) for i, conf in enumerate(boxes.conf) if int(boxes.cls[i]) == cls_id]
            avg_conf = sum(confs) / len(confs) * 100
            
            if ru_name == 'человек':
                word = 'человек' if count == 1 else ('человека' if 2 <= count <= 4 else 'человек')
            else:
                word = ru_name
            
            descriptions.append(f"{count} {word} ({int(avg_conf)}%)")
        
        text_desc = f"На изображении обнаружено: {', '.join(descriptions)}." if descriptions else "На изображении не обнаружено известных объектов."
        print(f" Описание: {text_desc}")
        
        return {
            'description': text_desc,
            'original_url': f'/static/original_{safe_filename}',
            'image_url': f'/static/output_{safe_filename}'
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f" Ошибка анализа изображения: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ================= 4. RAG ОТВЕТ НА ВОПРОС (/ask) =================
# (ИМЕННО ЭТОЙ ФУНКЦИИ НЕ ХВАТАЛО, ИЗ-ЗА ЧЕГО БЫЛА ОШИБКА 404)
@app.post('/ask')
def ask(req: QuestionRequest):
    try:
        print(f" Получен вопрос: {req.question}")
        passages = search_documents(req.question, req.top_k)
        print(f" Найдено чанков: {len(passages)}")
        answer = generate_answer(req.question, passages)
        return {'answer': answer}
    except Exception as e:
        print(" ПРОИЗОШЛА ОШИБКА:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ================= 5. РАСПОЗНАВАНИЕ ПОРОД СОБАК (/predict_breed) + SQLITE БД =================
BREED_MODEL_PATH = os.path.join(BASE_DIR, 'dog_breeds_best.pt')
CLASSES_RU_PATH = os.path.join(BASE_DIR, 'classes_ru.json')
BREED_DB_PATH = os.path.join(BASE_DIR, 'dog_breeds.db')

breed_model = None

def get_breed_model():
    global breed_model
    if breed_model is None:
        print(f" Загрузка обученного классификатора пород собак ({BREED_MODEL_PATH})...")
        breed_model = YOLO(BREED_MODEL_PATH)
        print(" Обученный классификатор пород (120 пород) готов!")
    return breed_model

if os.path.exists(CLASSES_RU_PATH):
    with open(CLASSES_RU_PATH, 'r', encoding='utf-8') as f:
        DOG_BREEDS_RU = json.load(f)
else:
    DOG_BREEDS_RU = {}

def init_breed_db():
    with sqlite3.connect(BREED_DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS breeds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                class_name TEXT UNIQUE NOT NULL,
                name_ru TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                breed_id INTEGER REFERENCES breeds(id),
                top1_breed_ru TEXT NOT NULL,
                confidence REAL NOT NULL,
                top3_json TEXT NOT NULL,
                image_url TEXT NOT NULL,
                inference_ms REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        if DOG_BREEDS_RU:
            conn.executemany(
                "INSERT OR IGNORE INTO breeds (class_name, name_ru) VALUES (?, ?)",
                [(k.lower(), v) for k, v in DOG_BREEDS_RU.items()]
            )
        conn.commit()
    print(f" Локальная БД SQLite готова: {BREED_DB_PATH} ({len(DOG_BREEDS_RU)} пород)")

init_breed_db()

def save_breed_prediction(class_name: str, top1_ru: str, confidence: float, predictions: list, image_url: str, inference_ms: float):
    with sqlite3.connect(BREED_DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        row = conn.execute("SELECT id FROM breeds WHERE class_name = ?", (class_name.lower(),)).fetchone()
        breed_id = row[0] if row else None
        conn.execute(
            """
            INSERT INTO predictions (breed_id, top1_breed_ru, confidence, top3_json, image_url, inference_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (breed_id, top1_ru, confidence, json.dumps(predictions, ensure_ascii=False), image_url, inference_ms)
        )
        conn.commit()

@app.get("/breed_history")
def get_breed_history(limit: int = 8):
    try:
        with sqlite3.connect(BREED_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT p.id, p.top1_breed_ru, p.confidence, p.top3_json, p.image_url, p.inference_ms, p.created_at,
                       b.class_name
                FROM predictions p
                LEFT JOIN breeds b ON p.breed_id = b.id
                ORDER BY p.id DESC
                LIMIT ?
                """,
                (limit,)
            ).fetchall()
            total_breeds = conn.execute("SELECT COUNT(*) FROM breeds").fetchone()[0]
            total_preds = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        items = []
        for r in rows:
            items.append({
                "id": r["id"],
                "breed": r["top1_breed_ru"],
                "class_name": r["class_name"],
                "confidence": r["confidence"],
                "predictions": json.loads(r["top3_json"]),
                "image_url": r["image_url"],
                "inference_ms": r["inference_ms"],
                "created_at": r["created_at"],
            })
        return {"total_breeds": total_breeds, "total_predictions": total_preds, "items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_breed")
async def predict_breed(file: UploadFile):
    try:
        t0 = time.perf_counter()
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Не удалось прочитать изображение.")

        # 1. Ищем собаку через YOLO, чтобы обрезать лишний фон и отсечь других животных/объекты
        det_results = yolo_model(img, conf=0.25)[0]
        dog_boxes = []
        other_objects = []
        for box in det_results.boxes:
            cls_name = det_results.names[int(box.cls[0])]
            conf_val = float(box.conf[0])
            if cls_name == 'dog':
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                area = (x2 - x1) * (y2 - y1)
                dog_boxes.append((area, x1, y1, x2, y2))
            elif conf_val >= 0.30:
                other_objects.append(cls_name)

        crop_img = img
        found_dog_box = False
        if dog_boxes:
            found_dog_box = True
            _, x1, y1, x2, y2 = max(dog_boxes, key=lambda b: b[0])
            h, w = img.shape[:2]
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            crop_img = img[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
        elif other_objects:
            return {
                'found': False,
                'message': 'На изображении не найдена собака (обнаружен другой объект). Пожалуйста, загрузите фото собаки.'
            }

        # 2. Классифицируем породу нашей дообученной моделью (120 пород Stanford Dogs)
        cls_model = get_breed_model()
        cls_res = cls_model(crop_img)[0]
        top3_indices = cls_res.probs.top5[:3]
        top3_confs = cls_res.probs.top5conf[:3].tolist()

        # Если детектор не нашёл ни собаку, ни другие объекты — требуем высокую уверенность классификатора (>= 85%)
        if not found_dog_box and top3_confs[0] < 0.85:
            return {
                'found': False,
                'message': 'На изображении не удалось найти собаку. Попробуйте загрузить более чёткое фото.'
            }

        predictions = []
        top1_class_key = cls_res.names[int(top3_indices[0])].lower()
        for idx, conf in zip(top3_indices, top3_confs):
            eng_name = cls_res.names[int(idx)]
            ru_name = DOG_BREEDS_RU.get(eng_name.lower(), eng_name.replace('_', ' ').title())
            percent = round(float(conf) * 100, 1)
            predictions.append({
                'breed': ru_name,
                'eng': eng_name.replace('_', ' '),
                'confidence': percent
            })

        # Сохраняем превью для отображения в окне
        safe_filename = f"dog_{uuid.uuid4().hex}.jpg"
        preview_path = os.path.join(BASE_DIR, 'static', safe_filename)
        cv2.imwrite(preview_path, crop_img if found_dog_box else img)
        image_url = f'/static/{safe_filename}'
        inference_ms = round((time.perf_counter() - t0) * 1000, 1)

        top = predictions[0]
        summary = f"Наиболее вероятная порода: {top['breed']} ({top['confidence']}%)."

        # 3. Сохраняем результат в локальную БД SQLite (dog_breeds.db)
        save_breed_prediction(top1_class_key, top['breed'], top['confidence'], predictions, image_url, inference_ms)

        return {
            'found': True,
            'image_url': image_url,
            'predictions': predictions,
            'summary': summary,
            'inference_ms': inference_ms
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ================= ЗАПУСК СЕРВЕРА =================
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == '__main__':
    import uvicorn
    print(' Запуск сервера... Откройте в браузере: http://localhost:8000')
    uvicorn.run(app, host='0.0.0.0', port=8000)