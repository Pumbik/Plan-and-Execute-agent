"""
Завдання 3: Agentic RAG на базі ChromaDB.
Містить корпоративну базу знань (10 документів для домену аналітики продажів)
та інструмент search_knowledge, який агент викликає самостійно за потреби.
"""

import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

load_dotenv()

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "sales_analytics_knowledge"

# ==========================================
# КОРПОРАТИВНА БАЗА ЗНАНЬ (10 ДОКУМЕНТІВ)
# ==========================================

KNOWLEDGE_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_kpi_margin",
        "topic": "KPI маржинальності",
        "text": (
            "Цільова валова маржинальність компанії за категоріями на 2025 рік становить: "
            "Electronics — не менше 32%, Furniture — не менше 38%, Office Supplies — не менше 48%. "
            "Якщо фактична маржинальність категорії падає нижче цільового порогу більш ніж на 2 відсоткові пункти, "
            "аналітик зобов'язаний ініціювати перегляд прайсу або собівартості постачальників."
        ),
    },
    {
        "id": "doc_anomaly_policy",
        "topic": "Політика розслідування аномалій",
        "text": (
            "Згідно з регламентом внутрішнього аудиту, будь-яке замовлення зі статистичним відхиленням "
            "Z-score > 2.0 або за межами 1.5*IQR за виручкою (revenue) чи кількістю (units) класифікується як аномалія. "
            "Для аномалій за виручкою понад 50 000 USD потрібно перевірити наявність підписаного B2B-контракту "
            "та окремо рахувати показники регіону з викидом і без нього, щоб не спотворювати квартальні рейтинги."
        ),
    },
    {
        "id": "doc_refund_hitl",
        "topic": "Політика повернень і HITL",
        "text": (
            "Повернення коштів та оформлення кредит-нот (refund) належать до незворотних фінансових операцій. "
            "Автоматичне виконання повернень без підтвердження людини заборонено незалежно від суми. "
            "Для сум до 5 000 USD потрібне схвалення старшого аналітика, від 5 000 до 25 000 USD — фінансового менеджера, "
            "а понад 25 000 USD — фінансового директора (CFO) із письмовим актом звірки."
        ),
    },
    {
        "id": "doc_regional_quotas",
        "topic": "Регіональні квоти продажів",
        "text": (
            "План продажів (квота виручки) за період січень–квітень 2025 року встановлено на рівні: "
            "Kyiv — 100 000 USD, Lviv — 50 000 USD, Dnipro — 45 000 USD, Odesa — 40 000 USD. "
            "Регіон, який не виконав квоту більш ніж на 10%, потрапляє до списку пріоритетного маркетингового підсилення "
            "на наступний квартал."
        ),
    },
    {
        "id": "doc_b2b_b2c_rules",
        "topic": "Умови сегментів B2B та B2C",
        "text": (
            "Сегмент B2B працює за безготівковим розрахунком із відстрочкою платежу до 30 календарних днів "
            "та корпоративною знижкою до 10% при замовленні від 15 000 USD. "
            "Сегмент B2C передбачає 100% передоплату та стандартне право на повернення товару протягом 14 днів "
            "за умови збереження товарного вигляду."
        ),
    },
    {
        "id": "doc_enterprise_servers",
        "topic": "Правила продажу Server Rack",
        "text": (
            "Товарна позиція Server Rack належить до корпоративного обладнання (Enterprise Electronics) "
            "і постачається виключно під індивідуальні тендери в сегменті B2B. "
            "Високі чеки за цією позицією (від 80 000 USD) є очікуваними для проєктних угод, "
            "проте перед закриттям кварталу такі замовлення підлягають обов'язковій верифікації службою комплаєнсу."
        ),
    },
    {
        "id": "doc_bulk_office_supplies",
        "topic": "Гуртові закупівлі канцтоварів",
        "text": (
            "Для категорії Office Supplies (зокрема Paper Pack та Printer Ink) замовлення обсягом від 150 одиниць "
            "класифікуються як гуртові корпоративні поставки. "
            "Такі замовлення часто створюють статистичні викиди в колонці units, але є штатною сезонною практикою "
            "B2B-клієнтів і не вважаються шахрайством, якщо ціна за одиницю відповідає прайсу."
        ),
    },
    {
        "id": "doc_reporting_sla",
        "topic": "SLA фінансової звітності",
        "text": (
            "Закриття місячної звітності продажів відбувається до 5-го робочого дня наступного місяця. "
            "Офіційна звітність охоплює лише чотири активні регіональні хаби: Kyiv, Lviv, Odesa та Dnipro. "
            "Запити щодо інших міст (наприклад, Kharkiv або Vinnytsia) мають повертати повідомлення про відсутність хабу "
            "та рекомендацію звернутися до найближчого активного регіонального офісу."
        ),
    },
    {
        "id": "doc_manager_bonuses",
        "topic": "Бонусна політика менеджерів",
        "text": (
            "Регіональні менеджери отримують квартальний бонус у розмірі 2% від сумарного прибутку (profit) регіону "
            "за умови виконання квоти виручки не менше ніж на 95%. "
            "Якщо понад 50% виручки регіону сформовано одним разовим аномальним контрактом, "
            "бонус за цим контрактом нараховується за зниженою ставкою 1% після підтвердження оплати."
        ),
    },
    {
        "id": "doc_audit_compliance",
        "topic": "Вимоги до аудиту та логування",
        "text": (
            "Усі дії ШІ-агентів у фінансовій аналітиці повинні мати прозорий слід аудиту: збережений план дій, "
            "перелік викликаних інструментів, джерела довідкових правил із бази знань та факт підтвердження людини "
            "для будь-яких операцій зміни даних. Логи стану зберігаються в реляційному сховищі (SQLite) щонайменше 90 днів."
        ),
    },
]


# ==========================================
# ІНІЦІАЛІЗАЦІЯ CHROMADB (PERSISTENT)
# ==========================================

_COLLECTION = None


def get_knowledge_collection():
    """Повертає ініціалізовану колекцію ChromaDB з OpenAI-ембедингами (кешується на диску)."""
    global _COLLECTION
    if _COLLECTION is not None:
        return _COLLECTION

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Не знайдено OPENAI_API_KEY у змінних середовища або .env.")

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
    )
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    # Ідемпотентне завантаження: додаємо або оновлюємо документи без дублікатів
    if collection.count() < len(KNOWLEDGE_DOCUMENTS):
        collection.upsert(
            ids=[d["id"] for d in KNOWLEDGE_DOCUMENTS],
            documents=[d["text"] for d in KNOWLEDGE_DOCUMENTS],
            metadatas=[{"topic": d["topic"]} for d in KNOWLEDGE_DOCUMENTS],
        )

    _COLLECTION = collection
    return _COLLECTION


# ==========================================
# AGENTIC RAG TOOL: search_knowledge
# ==========================================

class KnowledgeSearchInput(BaseModel):
    """Параметри семантичного пошуку в корпоративній базі знань."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        description="Пошуковий запит природною мовою про правила, KPI, квоти, ліміти або політики компанії."
    )
    top_k: int = Field(
        default=3,
        description="Кількість найбільш релевантних документів для повернення (1-5)."
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if len(v) < 3:
            raise ValueError("Пошуковий запит має містити щонайменше 3 символи.")
        return v

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("Параметр top_k має бути в межах від 1 до 5.")
        return v


@tool(args_schema=KnowledgeSearchInput)
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Семантичний пошук у корпоративній базі знань компанії (Agentic RAG / ChromaDB).

    Використовуйте цей інструмент, коли потрібна ДОВІДКОВА інформація:
    цільові KPI маржинальності, регіональні квоти продажів, політика розслідування аномалій,
    правила та ліміти погодження повернень (refund / HITL), умови B2B/B2C, бонусна політика
    або SLA звітності.
    НЕ використовуйте для обчислення фактичних цифр із датасету продажів (для цього є
    get_summary_stats, group_and_aggregate, filter_and_rank_records, detect_anomalies).

    Args:
        query: Запит про корпоративні правила, нормативи чи політики.
        top_k: Кількість релевантних документів (за замовчуванням 3).

    Returns:
        Топ-k релевантних фрагментів із корпоративної бази знань.
    """
    collection = get_knowledge_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    ids = results.get("ids", [[]])[0]

    if not docs:
        return "У базі знань не знайдено релевантних документів."

    blocks = []
    for doc_id, meta, text in zip(ids, metas, docs):
        topic = meta.get("topic", "Без теми") if meta else "Без теми"
        blocks.append(f"[{doc_id} | {topic}]\n{text}")
    return "\n---\n".join(blocks)


if __name__ == "__main__":
    col = get_knowledge_collection()
    print(f"База знань ініціалізована: завантажено {col.count()} документів у '{CHROMA_PATH}'.\n")

    test_queries = [
        "Які регіональні квоти продажів на 2025 рік?",
        "Хто має погоджувати повернення коштів на 15 000 USD?",
        "Як трактувати аномалію Server Rack понад 50 000 USD?",
    ]
    for q in test_queries:
        print(f"Запит: {q}")
        print(search_knowledge.invoke({"query": q, "top_k": 2}))
        print("=" * 65)
