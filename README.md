# Plan-and-Execute агент із пам'яттю (SQLite), Agentic RAG та HITL

## Про проєкт

Реалізовано автономного агента аналітика даних на базі **LangGraph** з архітектурою **Plan-and-Execute** (розширення ReAct-агента з ДЗ №1). Агент працює на **OpenAI API (`gpt-4o-mini`)** та поєднує три production-механізми:
1. **Persistence (`SqliteSaver`)** — збереження контрольних точок стану на диск (`agent_state.db`) з відновленням після зупинки та ізоляцією сесій за `thread_id`.
2. **Agentic RAG (`ChromaDB`)** — корпоративна база знань із 10 документів, до якої агент звертається самостійно через `search_knowledge` лише тоді, коли потрібні правила, квоти чи KPI.
3. **Human-in-the-Loop (`interrupt` / `Command(resume=...)`)** — примусова зупинка графа перед виконанням незворотної фінансової операції з підтримкою сценаріїв `approve`, `reject` та `modify`.

## Доменна задача та інструменти

* **Домен:** корпоративна аналітика продажів B2B / B2C за 2025 рік (16 замовлень по 4 регіонах України: `Kyiv`, `Lviv`, `Odesa`, `Dnipro`; категорії: `Electronics`, `Furniture`, `Office Supplies`).
* **Аналітичні інструменти (`tools.py`, перевикористані з ДЗ №1, Pydantic v2):**
  * `get_summary_stats` — базова описова статистика (`sum`, `mean`, `median`, `min`, `max`, `std`, `count`) з опціональними фільтрами.
  * `group_and_aggregate` — групування та агрегація (`GROUP BY`) за регіоном, категорією, місяцем, продуктом або сегментом.
  * `filter_and_rank_records` — фільтрація й ранжування конкретних замовлень (`order_id`).
  * `detect_anomalies` — статистичний пошук викидів методами `zscore` або `iqr`.
* **RAG-інструмент (`knowledge.py`):**
  * `search_knowledge` — семантичний пошук топ-k документів у ChromaDB за корпоративними правилами й нормативами.
* **Ризиковий інструмент (`tools.py`):**
  * `process_order_refund` — незворотне оформлення повернення коштів (кредит-ноти) за `order_id` із валідацією існування замовлення та перевіркою, що сума повернення не перевищує його виручку.

## Архітектура Plan-and-Execute

Граф `StateGraph(PlanExecuteState)` складається з трьох вузлів:

```text
START ──▶ planner ──▶ executor ──▶ replanner ──▶ END
                         ▲              │
                         └────(loop)────┘
```

* **`planner`** — генерує покроковий план (`goal`, `steps`) через `with_structured_output(Plan)` з урахуванням каталогу доступних інструментів.
* **`executor`** — виконує один поточний крок плану (`plan[current_step]`), обираючи потрібні інструменти (`bind_tools`). У HITL-режимі (`hitl.py`) перехоплює виклик будь-якого інструменту з `RISKY_TOOL_NAMES` через `interrupt()`.
* **`replanner`** — аналізує проміжні результати через `with_structured_output(ReplanDecision)` і приймає рішення:
  * `continue` — перейти до наступного кроку;
  * `replan` — оновити залишкові кроки плану (з обмеженням `MAX_REPLANS = 2`);
  * `finish` — завершити граф і сформувати структуровану фінальну відповідь (`final_answer`).
* **Checkpointer (`SqliteSaver`):** кожен перехід між вузлами фіксується у файлі `agent_state.db` із прив'язкою до `configurable.thread_id`.

## База знань (Agentic RAG / ChromaDB)

Векторне сховище (`./chroma_db`, колекція `sales_analytics_knowledge`, ембединги `OpenAI text-embedding-3-small`) містить **10 корпоративних документів**:

| ID документа | Тема | Ключовий зміст |
| :--- | :--- | :--- |
| `doc_kpi_margin` | KPI маржинальності | Цільові пороги маржі: Electronics ≥32%, Furniture ≥38%, Office Supplies ≥48% |
| `doc_anomaly_policy` | Політика аномалій | Правила аудиту викидів (`Z-score > 2.0`, `1.5*IQR`), перевірка угод >50 000 USD |
| `doc_refund_hitl` | Політика повернень | Обов'язковий HITL; ліміти: <5k (старший аналітик), 5k–25k (фінменеджер), >25k (CFO + акт) |
| `doc_regional_quotas` | Регіональні квоти | План виручки за 4 міс.: Kyiv 100k, Lviv 50k, Dnipro 45k, Odesa 40k |
| `doc_b2b_b2c_rules` | Умови B2B / B2C | Відстрочка 30 днів і знижка до 10% для B2B; 100% передоплата й 14 днів повернення для B2C |
| `doc_enterprise_servers` | Продаж Server Rack | Тендерне B2B-обладнання з чеками від 80 000 USD і комплаєнс-верифікацією |
| `doc_bulk_office_supplies` | Гуртові канцтовари | Поставки від 150 одиниць — штатна B2B-практика, а не шахрайство |
| `doc_reporting_sla` | SLA звітності | Закриття до 5-го робочого дня; 4 активні хаби (Kyiv, Lviv, Odesa, Dnipro) |
| `doc_manager_bonuses` | Бонусна політика | 2% від прибутку при ≥95% квоти; 1% на разовий аномальний контракт >50% виручки |
| `doc_audit_compliance` | Вимоги до аудиту | Обов'язковий слід плану, інструментів, джерел RAG і підтвердження людини (SQLite ≥90 днів) |

## Ризиковий tool та HITL Flow

Для незворотної операції `process_order_refund` реалізовано повний цикл Human-in-the-Loop (`hitl.py`):
1. Коли `executor` формує `tool_call` для `process_order_refund`, перед викликом функції спрацьовує `interrupt(payload)` із назвою інструменту, запропонованими аргументами та описом кроку.
2. LangGraph зупиняє виконання (`snapshot.next == ('executor',)`), зберігає стан у `agent_state.db` і передає керування оператору.
3. Оператор відновлює той самий `thread_id` викликом `app.invoke(Command(resume=...), config=config)`:
   * **`approve`** — виконує `process_order_refund` із початковими параметрами та фіксує транзакцію у `REFUND_LOG`.
   * **`reject`** — блокує виклик інструменту, повертає причину відмови в стан графа й завершує задачу без змін.
   * **`modify`** — підставляє оновлені аргументи оператора (`modified_args`), проходить повторну Pydantic-валідацію й виконує операцію з новими умовами.

## Інструкція запуску

1. Клонувати репозиторій і перейти в директорію проєкту:
   ```bash
   git clone <repo-url>
   cd hw2_plan_execute
   ```
2. Створити й активувати віртуальне середовище:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
3. Встановити залежності:
   ```bash
   pip install -r requirements.txt
   ```
4. Створити файл `.env` у корені проєкту та додати API-ключ OpenAI:
   ```env
   OPENAI_API_KEY=sk-ваш_ключ
   ```
5. Запустити перевірки по черзі:
   ```bash
   python tools.py         # Перевірка аналітичних tools і валідації process_order_refund
   python knowledge.py     # Індексація 10 документів у ChromaDB та тест search_knowledge
   python plan_execute.py  # Демо Plan-and-Execute, Agentic RAG та відновлення зі SqliteSaver
   python hitl.py          # Демо HITL-сценаріїв (approve, reject, modify) поверх agent_state.db
   ```

## Аналіз результатів

* **Plan-and-Execute + адаптивний Replanning:**
  * У комбінованому аудиті (`demo-combined-audit`) і запиті по даних (`demo-data-only`) `replanner` достроково завершив виконання (`4/5` і `2/3` кроків), щойно всі необхідні цифри та правила були зібрані — це економить виклики LLM порівняно зі сліпим проходженням плану.
  * У HITL-сценаріях `replanner` динамічно перебудовував кроки після звернення до бази знань (`hitl-approve`) та після відмови оператора (`hitl-reject`), коректно переводячи діалог у пояснення вимог політики компанії.
* **Agentic RAG (вибір між базою знань і tools):**
  * На чисто довідковий запит (`demo-rag-only`) агент використав виключно `search_knowledge`.
  * На чисто числовий запит (`demo-data-only`) — лише аналітичні інструменти без звернення до ChromaDB.
  * На комплексний запит (`demo-combined-audit`) — поєднав довідкові квоти/бонуси з бази знань із фактичними розрахунками по датасету та детекцією аномалій.
* **Persistence (`SqliteSaver`):**
  * У `demo-recovery-001` виконання було перерване посередині плану (`next = ('executor',)`), підключення до БД закрите, а новий екземпляр графа успішно відновив збережений план і проміжні результати з `agent_state.db` без повторного запуску `planner`.
  * Усі 7 сесій (`demo-rag-only`, `demo-data-only`, `demo-combined-audit`, `demo-recovery-001`, `hitl-approve`, `hitl-reject`, `hitl-modify`) зберігаються в `agent_state.db` повністю незалежно.
* **Спостереження та уроки з HITL:**
  * Усі три сценарії зупинялися на `interrupt()` перед виконанням `process_order_refund`: у фінальному `REFUND_LOG` зафіксовано лише `ORD-1005` (`3000.0 USD`, `approve`) та `ORD-1001` (`4500.0 USD`, `modify`), тоді як `ORD-1009` (`50000.0 USD`, `reject`) було гарантовано заблоковано.
  * **Виявлений нюанс архітектури:** під час першого прогону `executor` отримував лише узагальнену ціль `goal` без оригінального `HumanMessage`, через що після перепланування втратив точний текст причини повернення і згенерував загальну фразу. Передача початкового запиту користувача в контекст `executor` і явна позначка завершення після `[HITL: MODIFIED]` усунули втрату контексту та повторний виклик ризикового інструменту.
* **Технічне рішення щодо ChromaDB:** через конфлікт версій локальної ONNX-обгортки `chromadb` із бібліотекою `tokenizers` у Python 3.13 використано `OpenAIEmbeddingFunction("text-embedding-3-small")`, що додатково підвищило якість семантичного пошуку українською мовою.

## Структура проєкту

| Файл | Призначення |
| :--- | :--- |
| `tools.py` | Датасет продажів, 4 аналітичні tools + ризиковий `process_order_refund` із Pydantic v2 |
| `knowledge.py` | Корпоративна база знань (10 документів), ініціалізація ChromaDB та `search_knowledge` |
| `plan_execute.py` | Граф `planner → executor → replanner`, `SqliteSaver` і 4 демонстраційні сценарії |
| `hitl.py` | HITL-обгортка `executor` з `interrupt()` та прогін сценаріїв `approve`, `reject`, `modify` |
| `agent_state.db` | Файл SQLite зі збереженими контрольними точками всіх сесій |
| `requirements.txt` | Список залежностей проєкту |
| `README.md` | Опис архітектури, бази знань, HITL flow, інструкція запуску та аналіз |
