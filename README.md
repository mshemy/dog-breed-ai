# Dog Breed AI — распознавание пород собак и локальный ИИ-ассистент

Веб-приложение на **FastAPI** для распознавания **120 пород собак** по фотографии (двухэтапный конвейер `YOLOv8n` + дообученная `YOLOv8n-cls` на датасете Stanford Dogs) с историей запросов в **SQLite**, голосовым вводом/озвучкой и базовым RAG-чатом.

## Структура проекта

```text
├── app.py                        # Сервер FastAPI, CV-конвейер, SQLite и RAG
├── interface.html                # Веб-интерфейс приложения
├── dog_breeds_best.pt            # Веса дообученной модели классификации (120 пород)
├── classes_ru.json               # Словарь русских названий пород
├── dog_breeds.db                 # Локальная БД SQLite (таблицы breeds и predictions)
├── train_dog_breeds_colab.ipynb  # Ноутбук обучения модели в Google Colab
├── requirements.txt              # Зависимости Python
├── static/                       # Превью обработанных изображений
├── coursework_results/           # CSV-таблицы метрик и отчёт по классам
└── rag_labs/                     # Скрипты, лекции и эксперименты по RAG
```

## Запуск проекта

1. **Создайте виртуальное окружение и установите зависимости:**
   ```bash
   python -m venv rag_env
   rag_env\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Запустите сервер:**
   ```bash
   python app.py
   ```

3. **Откройте в браузере:**
   http://localhost:8000

> Распознавание пород собак, история в SQLite, анализ изображений и голосовой ввод работают сразу локально на CPU. Для работы RAG-чата (`/ask`) дополнительно требуются запущенные PostgreSQL (`pgvector`, БД `rag_db`) и Ollama (`nomic-embed-text`, `ministral-3:3b`).
