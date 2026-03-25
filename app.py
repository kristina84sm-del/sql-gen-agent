"""
Flask-приложение: профессиональный генератор SQL, Mermaid ER-диаграмм,
mock-данных и архитектурный аудит через OpenAI API.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from openai import OpenAI

# Загружаем переменные окружения из .env (API-ключ и т.д.)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

app = Flask(__name__)

# Код доступа для защиты запросов к OpenAI.
# Если ENV переменная не задана — запросы будут отклоняться.
ACCESS_CODE = os.getenv("ACCESS_CODE", "").strip()


@app.before_request
def require_access_code_for_openai():
    """
    Защищает эндпоинты, которые обращаются к OpenAI.
    Если access code отсутствует или неверный — OpenAI НЕ вызываем.
    """
    if request.method != "POST":
        return None

    if request.path not in {"/generate", "/analyze_architecture", "/generate_mock_data"}:
        return None

    if not ACCESS_CODE:
        return jsonify({"error": "Серверный ACCESS_CODE не задан в .env"}), 500

    provided = request.headers.get("X-Access-Code", "").strip()
    if not provided and request.is_json:
        body = request.get_json(silent=True) or {}
        provided = (body.get("access_code") or body.get("accessCode") or "").strip()

    if not provided:
        return jsonify({"error": "Код доступа не указан (access code)."}), 401

    if provided != ACCESS_CODE:
        return jsonify({"error": "Неверный код доступа (access code)."}), 401

    return None


def load_config():
    """Читает настройки UI и параметров по умолчанию из config.json."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def get_openai_client():
    """
    Создаёт клиент OpenAI. Ключ берётся из переменной окружения OPENAI_API_KEY.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Не задан OPENAI_API_KEY в .env")
    return OpenAI(api_key=api_key)


# Кэшируем конфиг при старте (достаточно для этого приложения)
CONFIG = load_config()

# Валидация и эвристики


def _safe_float(value: Any, default: float) -> float:
    """Безопасно парсит float (например, для температуры)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _clamp_temperature(value: float) -> float:
    t_min = float(CONFIG["temperature_min"])
    t_max = float(CONFIG["temperature_max"])
    return max(t_min, min(t_max, value))


def _validate_model(requested: str) -> str:
    allowed = {m["id"] for m in CONFIG["models"]}
    model = (requested or "").strip()
    return model if model in allowed else CONFIG["default_model"]


def is_likely_sql(text: str) -> bool:
    """Эвристика: похоже ли содержимое на SQL (DDL/DML/запрос)."""
    t = (text or "").strip().lower()
    if len(t) < 20:
        return False
    return bool(
        re.search(
            r"\b(create\s+table|alter\s+table|drop\s+table|truncate\s+table|insert\s+into|update\s+|delete\s+from|select\s+.+\s+from|with\s+\w+\s+as)\b",
            t,
        )
    )


def get_openai_json(*, client: OpenAI, model: str, temperature: float, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """
    Вызов OpenAI с обязательным JSON-ответом.
    Возвращает распарсенный JSON-объект.
    """
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    raw = (completion.choices[0].message.content or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"Модель вернула невалидный JSON. raw={raw[:500]}")


# Системный промпт для генерации (контекст проекта, reverse engineering).
GENERATION_SYSTEM_PROMPT = """
Ты эксперт по SQL и реляционному проектированию (ER-моделирование).

Верни ТОЛЬКО один JSON-объект (без markdown-ограждений, без текста до или после) со структурой:
{
  "er_diagram": "Mermaid-код блока erDiagram. Должно начинаться строкой 'erDiagram'.",
  "sql": "Итоговый SQL: SELECT/операция или восстановленный/нормализованный SQL, если вход был SQL.",
  "explanation": "Краткое объяснение логики запроса/восстановления по-русски"
}

Правила для er_diagram:
- Используй синтаксис Mermaid 'erDiagram' (первая строка: erDiagram).
- Для сущностей используй блок сущности в формате:
  TABLE_NAME {
    type column_name PK
    type column_name
  }
- Внешние ключи отражай либо через PK/FK в полях, либо через отношения с кардинальностью (||--o{ и т.п.).
- НИЧЕГО не выдумывай:
  - Секции структуры считаются пустыми, если в user-сообщении указано:
    EXISTING_SCHEMA_STATUS=EMPTY и/or INPUT_SQL_STATUS=EMPTY.
  - Если в user-сообщении есть секция EXISTING_SCHEMA (она НЕ пустая) — ВСЕ таблицы, колонки и связи в er_diagram/SQL должны соответствовать ТОЛЬКО ей.
  - Если EXISTING_SCHEMA пустая и в user-сообщении есть секция INPUT_SQL — работай как обратный инжиниринг: извлеки таблицы/колонки/ключи ТОЛЬКО из INPUT_SQL.
  - Если обе секции пустые — проектируй структуру с нуля под задачу пользователя.

Правила для sql:
- SQL должен быть согласован с er_diagram.
- Учитывай DIALECT (диалект SQL) из user-сообщения.

Правила для explanation:
- Кратко поясни, какие предположения сделаны (если исходных данных недостаточно).
"""


ANALYZE_SYSTEM_PROMPT = """
Ты архитектор баз данных. У тебя есть ER-диаграмма в Mermaid (тип 'erDiagram').

Верни ТОЛЬКО JSON:
{
  "audit": "Текст аудита на русском (можно markdown). Включи: проверки 1NF/2NF/3NF, наличие циклов зависимостей по FK, рекомендации по индексам. Ясно отметь допущения/ограничения."
}

Требования:
- Восстанови ключи (PK/FK) по Mermaid, если они есть.
- Проверь нормальные формы 1NF/2NF/3NF (если по диаграмме нельзя строго доказать — укажи это).
- Проверь циклические зависимости по направлениям FK (A -> B и B -> A или длиннее).
- Дай рекомендации по индексам под типовые операции JOIN/WHERE, основываясь на связях и ключах.
"""


MOCK_DATA_SYSTEM_PROMPT = """
Ты генератор mock data (INSERT) для тестирования.

Пользователь передает ER-диаграмму в Mermaid ('erDiagram') и DIALECT.

Верни ТОЛЬКО JSON:
{
  "inserts": "SQL INSERT команды (с явным списком колонок). Количество строк: небольшое, ориентируйся на 3-5 на таблицу.",
  "notes": "Короткие заметки (допущения, порядок вставок при FK, кол-во строк)."
}

Правила:
- Не добавляй таблицы/колонки, которых нет в ERD.
- Согласуй значения с PK/FK (сначала вставляй родительские таблицы, затем зависимые).
- Учитывай DIALECT в синтаксисе (кавычки/формат даты и т.п., если нужно).
"""


@app.route("/")
def index():
    """Главная страница с формой и отображением результата."""
    return render_template("index.html", config=CONFIG)


@app.route("/generate", methods=["POST"])
def generate():
    """
    Принимает JSON:
      user_prompt, temperature, model, dialect, existing_schema, business_rules.

    Возвращает JSON:
      er_diagram, sql, explanation или объект ошибки.
    """
    data = request.get_json(silent=True) or {}
    user_prompt = (data.get("user_prompt") or "").strip()
    if not user_prompt:
        return jsonify({"error": "Введите текст запроса."}), 400
    temperature = _clamp_temperature(_safe_float(data.get("temperature", CONFIG["temperature_default"]), CONFIG["temperature_default"]))
    model = _validate_model(data.get("model"))
    dialect = (data.get("dialect") or "PostgreSQL").strip()
    existing_schema = (data.get("existing_schema") or "").strip()
    business_rules = (data.get("business_rules") or "").strip()
    has_existing_schema = bool(existing_schema)

    try:
        client = get_openai_client()
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    try:
        user_prompt_is_sql = is_likely_sql(user_prompt)
        reverse_mode = user_prompt_is_sql and not has_existing_schema
        input_sql_block = user_prompt if reverse_mode else ""

        priority = (
            "PRIORITY: "
            "1) Если EXISTING_SCHEMA НЕ пустая — это единственный источник структуры "
            "и нужно строго использовать только таблицы/колонки из нее. "
            "2) Если EXISTING_SCHEMA пустая и есть INPUT_SQL — работай как reverse engineering по INPUT_SQL. "
            "3) Если обе секции структуры отсутствуют — проектируй базу с нуля под задачу."
        )

        user_task_text = user_prompt if not reverse_mode else "(Текст вставлен как SQL; источник структуры — INPUT_SQL. USER_TASK здесь используется минимально.)"

        user_message = f"""DIALECT: {dialect}

{priority}

USER_TASK:
{user_task_text}

EXISTING_SCHEMA_STATUS: {"NOT_EMPTY" if has_existing_schema else "EMPTY"}
EXISTING_SCHEMA (DDL или список таблиц/колонок; если статус EMPTY — не используем как источник структуры):
{existing_schema if existing_schema else ""}

BUSINESS_RULES (опционально, специфические бизнес/логические правила):
{business_rules if business_rules else "(пусто)"}

INPUT_SQL_STATUS: {"NOT_EMPTY" if input_sql_block else "EMPTY"}
INPUT_SQL (используется ТОЛЬКО если EXISTING_SCHEMA_STATUS=EMPTY):
{input_sql_block if input_sql_block else ""}

Сгенерируй Mermaid ERD и итоговый SQL под задачу пользователя, соблюдая правила выше.
"""

        parsed = get_openai_json(
            client=client,
            model=model,
            temperature=temperature,
            system_prompt=GENERATION_SYSTEM_PROMPT,
            user_prompt=user_message,
        )
    except Exception as e:
        return jsonify({"error": f"Ошибка генерации: {e!s}"}), 502

    er_diagram = (parsed.get("er_diagram") or "").strip()
    sql_text = (parsed.get("sql") or "").strip()
    explanation = (parsed.get("explanation") or "").strip()

    if not sql_text:
        return jsonify({"error": "В ответе нет поля sql."}), 502

    return jsonify(
        {
            "er_diagram": er_diagram,
            "sql": sql_text,
            "explanation": explanation,
        }
    )


@app.route("/analyze_architecture", methods=["POST"])
def analyze_architecture():
    """
    Принимает JSON:
      mermaid_er, dialect, sql (опционально), model (опционально), temperature (опционально)
    Возвращает JSON:
      audit
    """
    data = request.get_json(silent=True) or {}
    mermaid_er = (data.get("mermaid_er") or "").strip()
    if not mermaid_er:
        return jsonify({"error": "Не передан Mermaid-код (mermaid_er)."}), 400

    dialect = (data.get("dialect") or "PostgreSQL").strip()
    sql_text = (data.get("sql") or "").strip()

    try:
        client = get_openai_client()
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    model = _validate_model(data.get("model") or CONFIG.get("default_model"))
    temperature = _clamp_temperature(_safe_float(data.get("temperature"), 0.2))

    user_message = f"""DIALECT: {dialect}

ERD (Mermaid 'erDiagram'):
{mermaid_er}

OPTIONAL_SQL (может помочь контекстом, но не является источником истины):
{sql_text if sql_text else "(не передан)"}
"""

    try:
        parsed = get_openai_json(
            client=client,
            model=model,
            temperature=temperature,
            system_prompt=ANALYZE_SYSTEM_PROMPT,
            user_prompt=user_message,
        )
    except Exception as e:
        return jsonify({"error": f"Ошибка аудита: {e!s}"}), 502

    audit = (parsed.get("audit") or "").strip()
    if not audit:
        return jsonify({"error": "В ответе нет поля audit."}), 502

    return jsonify({"audit": audit})


@app.route("/generate_mock_data", methods=["POST"])
def generate_mock_data():
    """
    Принимает JSON:
      mermaid_er, dialect, row_count_hint (опционально), model (опционально), temperature (опционально)
    Возвращает JSON:
      inserts, notes
    """
    data = request.get_json(silent=True) or {}
    mermaid_er = (data.get("mermaid_er") or "").strip()
    if not mermaid_er:
        return jsonify({"error": "Не передан Mermaid-код (mermaid_er)."}), 400

    dialect = (data.get("dialect") or "PostgreSQL").strip()
    row_count_hint = (data.get("row_count_hint") or "").strip()

    try:
        client = get_openai_client()
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    model = _validate_model(data.get("model") or CONFIG.get("default_model"))
    temperature = _clamp_temperature(_safe_float(data.get("temperature"), 0.4))

    user_message = f"""DIALECT: {dialect}
ROW_COUNT_HINT: {row_count_hint if row_count_hint else "(не задано)"}

ERD (Mermaid 'erDiagram'):
{mermaid_er}
"""

    try:
        parsed = get_openai_json(
            client=client,
            model=model,
            temperature=temperature,
            system_prompt=MOCK_DATA_SYSTEM_PROMPT,
            user_prompt=user_message,
        )
    except Exception as e:
        return jsonify({"error": f"Ошибка генерации mock data: {e!s}"}), 502

    # inserts может прийти от модели как строка или как список строк.
    inserts_val = parsed.get("inserts")
    if isinstance(inserts_val, list):
        inserts = "\n".join(str(x) for x in inserts_val).strip()
    elif isinstance(inserts_val, str):
        inserts = inserts_val.strip()
    else:
        inserts = str(inserts_val or "").strip()

    notes_val = parsed.get("notes")
    if isinstance(notes_val, list):
        notes = "\n".join(str(x) for x in notes_val).strip()
    elif isinstance(notes_val, str):
        notes = notes_val.strip()
    else:
        notes = str(notes_val or "").strip()
    if not inserts:
        return jsonify({"error": "В ответе нет поля inserts."}), 502

    return jsonify({"inserts": inserts, "notes": notes})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
