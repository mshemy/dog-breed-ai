import csv
import statistics

from rag_answer_lab import rag_answer



TESTS = [

    {
        "question": "Что такое машинное обучение и чем оно отличается от традиционного программирования?",
        "expected_keywords": ["данны", "закономерност", "правил"]
    },
    {
        "question": "В чем разница между обучением с учителем и обучением без учителя?",
        "expected_keywords": ["метк", "кластеризац", "размечен"]
    },
    {
        "question": "Для чего данные разделяют на обучающую, валидационную и тестовую выборки?",
        "expected_keywords": ["обучающ", "тестов", "валидац"]
    },
    {
        "question": "Что такое кросс-валидация и зачем она нужна?",
        "expected_keywords": ["k-fold", "фолд", "устойчив"]
    },
    {
        "question": "Что такое переобучение модели и какие способы борьбы с ним существуют?",
        "expected_keywords": ["переобуч", "шум", "dropout", "регуляриз"]
    },
    {
        "question": "Какие метрики качества используются для задач классификации?",
        "expected_keywords": ["accuracy", "precision", "recall", "f1"]
    },
    {
        "question": "Что такое признаки (features) и зачем нужна предобработка данных?",
        "expected_keywords": ["признак", "нормализац", "кодирован"]
    },
    {
        "question": "Что такое гиперпараметры и чем они отличаются от весов модели?",
        "expected_keywords": ["гиперпараметр", "настройк", "человек"]
    },
    {
        "question": "Из каких слоев обычно состоит типичная нейронная сеть?",
        "expected_keywords": ["входн", "скрыт", "выходн"]
    },
    {
        "question": "Зачем в нейронных сетях нужны функции активации и приведите пример популярной функции.",
        "expected_keywords": ["нелинейн", "relu", "сигмоид"]
    },
    {
        "question": "Как работает алгоритм обратного распространения ошибки (backpropagation)?",
        "expected_keywords": ["градиент", "обратн", "цепн"]
    },
    {
        "question": "В чем разница между batch gradient descent, SGD и mini-batch gradient descent?",
        "expected_keywords": ["пакетн", "стохастич", "мини-батч"]
    },
    {
        "question": "Как работает оптимизатор Adam и какие идеи он объединяет?",
        "expected_keywords": ["adam", "momentum", "rmsprop", "адаптив"]
    },
    {
        "question": "Что такое проблема затухающего градиента и как с ней борются?",
        "expected_keywords": ["затухающ", "relu", "clip", "остаточн"]
    },
    {
        "question": "Как размер мини-батча (batch size) влияет на обучение нейронной сети?",
        "expected_keywords": ["батч", "шум", "памят", "обобщ"]
    },

    # ==========================================
    # 5 ВОПРОСОВ БЕЗ ОТВЕТОВ (для проверки на галлюцинации)
    # expected_keywords пустой, чтобы скрипт не ожидал совпадений, 
    # но вы вручную проверите, ответила ли модель фразой "В предоставленном контексте ответа нет."
    # ==========================================
    {
        "question": "Как настроить маршрутизацию URL в веб-фреймворке Django?",
        "expected_keywords": []
    },
    {
        "question": "Какой классический рецепт приготовления французского круассана?",
        "expected_keywords": []
    },
    {
        "question": "Кто является создателем языка программирования Python и в каком году он был выпущен?",
        "expected_keywords": []
    },
    {
        "question": "Как использовать Docker Compose для одновременного запуска нескольких контейнеров?",
        "expected_keywords": []
    },
    {
        "question": "Какие существуют виды архитектурных стилей в веб-разработке, кроме REST?",
        "expected_keywords": []
    }
]



def keyword_score(answer, keywords):
    """
    Очень простая учебная метрика.
    Возвращает долю ключевых слов, найденных в ответе.
    """
    answer = answer.lower()

    if not keywords:
        return 0.0

    found = sum(
        1 for keyword in keywords
        if keyword.lower() in answer
    )

    return found / len(keywords)


def evaluate(k=5):
    results = []

    for number, test in enumerate(TESTS, start=1):
        result = rag_answer(
            question=test["question"],
            k=k,
        )

        score = keyword_score(
            result["answer"],
            test["expected_keywords"],
        )

        row = {
            "number": number,
            "question": test["question"],
            "answer": result["answer"],
            "score": score,
            "time": result["time"],
        }

        results.append(row)

        print("=" * 70)
        print(f"Вопрос {number}: {test['question']}")
        print(f"Ответ: {result['answer']}")
        print(f"Score: {score:.2f}")
        print(f"Time: {result['time']:.2f} sec")

    return results


def save_csv(results, filename="rag_results.csv"):
    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "number",
                "question",
                "answer",
                "score",
                "time",
            ],
        )

        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    for k in [1, 3, 5, 10]:
        print("\n\n")
        print("#" * 70)
        print(f"TOP-K = {k}")
        print("#" * 70)

        results = evaluate(k=k)

        avg_score = statistics.mean(
            item["score"] for item in results
        )
        avg_time = statistics.mean(
            item["time"] for item in results
        )

        print("\n=== ИТОГО ===")
        print(f"Top-K: {k}")
        print(f"Средний score: {avg_score:.2f}")
        print(f"Среднее время: {avg_time:.2f} sec")

        save_csv(
            results,
            filename=f"rag_results_k{k}.csv",
        )
