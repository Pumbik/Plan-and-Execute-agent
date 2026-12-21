"""
Завдання 1, 2 і 3:
- Plan-and-Execute граф у LangGraph (planner -> executor -> replanner) зі structured outputs;
- Agentic RAG через ChromaDB (search_knowledge) разом з аналітичними інструментами;
- Persistence через SqliteSaver (agent_state.db) з демонстрацією зупинки,
  відновлення стану та незалежності thread_id.
"""

import operator
import os
import sqlite3
from typing import Annotated, Any, Callable, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from knowledge import search_knowledge
from tools import SAFE_DATA_TOOLS

load_dotenv()

DB_PATH = "agent_state.db"
MAX_REPLANS = 2

# Базовий набір інструментів для Plan-and-Execute (аналітика + Agentic RAG)
PLAN_EXECUTE_TOOLS = [*SAFE_DATA_TOOLS, search_knowledge]


# ==========================================
# PYDANTIC-МОДЕЛІ ДЛЯ STRUCTURED OUTPUTS
# ==========================================

class Plan(BaseModel):
    """Структурований план виконання аналітичної задачі."""

    goal: str = Field(
        description="Стисле формулювання головної цілі запиту користувача."
    )
    steps: list[str] = Field(
        min_length=1,
        max_length=6,
        description=(
            "Послідовний список із 1–5 конкретних, атомарних кроків для досягнення цілі. "
            "Кожен крок має чітко вказувати дію та бажаний інструмент."
        ),
    )


class ReplanDecision(BaseModel):
    """Рішення вузла replanner після виконання чергового кроку."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "'continue' — перейти до наступного кроку поточного плану; "
            "'replan' — змінити залишкові кроки плану (якщо дані неповні або виникла помилка); "
            "'finish' — завершити роботу, бо всі потрібні дані зібрано й можна дати фінальну відповідь."
        )
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Новий список залишкових кроків (заповнюється ТІЛЬКИ якщо action='replan').",
    )
    reasoning: str = Field(
        description="Коротке обґрунтування рішення українською мовою."
    )
    final_answer: Optional[str] = Field(
        default=None,
        description=(
            "Повна структурована фінальна відповідь користувачу українською з конкретними цифрами "
            "та правилами (обов'язково заповнити, якщо action='finish')."
        ),
    )


# ==========================================
# СТАН ГРАФА PLAN-AND-EXECUTE
# ==========================================

class PlanExecuteState(TypedDict):
    """Стан графа, що зберігається у SqliteSaver між кроками й сесіями."""

    messages: Annotated[list[AnyMessage], operator.add]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool
    replan_count: int
    final_answer: str


# ==========================================
# ФАБРИКА LLM ТА ОПИС ІНСТРУМЕНТІВ
# ==========================================

def create_llm(model: Optional[str] = None) -> ChatOpenAI:
    """Створює клієнт OpenAI для вузлів графа."""
    model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=0)


def format_tools_catalog(tools: list[Any]) -> str:
    """Формує короткий каталог доступних інструментів для промпту planner."""
    lines = []
    for t in tools:
        first_line = (t.description or "").strip().splitlines()[0]
        lines.append(f"- {t.name}: {first_line}")
    return "\n".join(lines)


# ==========================================
# ПОБУДОВА ГРАФА LANGGRAPH
# ==========================================

def build_plan_execute_graph(
    tools: Optional[list[Any]] = None,
    checkpointer: Optional[Any] = None,
    custom_executor_factory: Optional[Callable[[Any, list[Any], bool], Callable[[PlanExecuteState], dict[str, Any]]]] = None,
    verbose: bool = True,
):
    """
    Будує та компілює LangGraph StateGraph:
    START -> planner -> executor -> replanner -> (executor | END).

    Параметр custom_executor_factory дозволяє підмінити вузол executor
    (використовується у hitl.py для додавання interrupt()).
    """
    active_tools = tools if tools is not None else PLAN_EXECUTE_TOOLS
    tools_by_name = {t.name: t for t in active_tools}
    tools_catalog = format_tools_catalog(active_tools)

    llm = create_llm()
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    executor_llm = llm.bind_tools(active_tools)

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол планування: створює покроковий Plan через structured outputs."""
        user_query = ""
        for msg in state["messages"]:
            if isinstance(msg, HumanMessage):
                user_query = str(msg.content)
                break

        prompt = (
            "Ти — архітектор плану для AI-аналітика даних корпоративних продажів за 2025 рік.\n"
            "Структура датасету: числові колонки (revenue, cost, profit, units), "
            "категоріальні (month, region [Kyiv, Lviv, Odesa, Dnipro], "
            "category [Electronics, Furniture, Office Supplies], product, segment [B2B, B2C]).\n\n"
            f"Доступні інструменти:\n{tools_catalog}\n\n"
            "Правила планування:\n"
            "1. Для корпоративних правил, квот, KPI маржинальності, лімітів повернень або бонусної політики "
            "завжди плануй крок із використанням 'search_knowledge'.\n"
            "2. Для фактичних цифр із датасету плануй відповідні аналітичні інструменти.\n"
            "3. Не додавай зайвий крок 'search_knowledge', якщо запит стосується лише цифр із датасету, "
            "і не додавай аналітичних кроків, якщо запит стосується лише довідкових правил.\n"
            "4. Створи стислий план із 1–5 конкретних кроків українською мовою.\n\n"
            f"Запит користувача: {user_query}"
        )

        plan_obj: Plan = planner_llm.invoke(prompt)
        if verbose:
            print(f"\n[PLANNER] Ціль: {plan_obj.goal}")
            for i, step in enumerate(plan_obj.steps, 1):
                print(f"  {i}. {step}")

        plan_text = "\n".join(f"{i}. {s}" for i, s in enumerate(plan_obj.steps, 1))
        return {
            "goal": plan_obj.goal,
            "plan": plan_obj.steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "replan_count": 0,
            "final_answer": "",
            "messages": [AIMessage(content=f"Складено план ({len(plan_obj.steps)} кроків):\n{plan_text}")],
        }

    def default_executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол виконання: виконує один поточний крок плану через інструменти."""
        step_idx = state["current_step"]
        plan = state["plan"]

        if step_idx >= len(plan):
            return {"completed": True}

        current_task = plan[step_idx]
        prev_results = "\n".join(state["results"]) if state["results"] else "ще немає"

        exec_prompt = (
            f"Головна ціль: {state['goal']}\n"
            f"Поточний крок ({step_idx + 1}/{len(plan)}): {current_task}\n"
            f"Попередні результати:\n{prev_results}\n\n"
            "Виконай ТІЛЬКИ поточний крок, викликавши потрібний інструмент (або кілька, якщо це один логічний крок). "
            "Не вигадуй цифри чи правила з голови."
        )

        response = executor_llm.invoke(exec_prompt)
        tool_calls = getattr(response, "tool_calls", None) or []

        outputs: list[str] = []
        called_names: list[str] = []

        if tool_calls:
            for tc in tool_calls:
                t_name = tc["name"]
                t_args = tc.get("args", {})
                called_names.append(t_name)
                tool_fn = tools_by_name.get(t_name)
                if tool_fn is None:
                    outputs.append(f"{t_name}: помилка — інструмент не знайдено.")
                    continue
                try:
                    tool_res = tool_fn.invoke(t_args)
                    outputs.append(f"{t_name}({t_args}) ->\n{tool_res}")
                except Exception as exc:
                    outputs.append(f"{t_name}({t_args}) -> ПОМИЛКА ВАЛІДАЦІЇ/ВИКОНАННЯ: {exc}")
            step_result = "\n\n".join(outputs)
        else:
            step_result = str(response.content)

        entry = f"Крок {step_idx + 1} [{current_task}] (tools={called_names}):\n{step_result}"
        if verbose:
            preview = step_result.replace("\n", " ")[:180]
            print(f"[EXECUTOR] Крок {step_idx + 1}/{len(plan)} | tools={called_names} -> {preview}...")

        return {
            "current_step": step_idx + 1,
            "results": [*state["results"], entry],
            "messages": [AIMessage(content=entry)],
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол перепланування: аналізує прогрес і вирішує continue / replan / finish."""
        plan = state["plan"]
        step_idx = state["current_step"]
        results = state["results"]
        replan_count = state.get("replan_count", 0)
        remaining = plan[step_idx:]

        results_block = "\n\n".join(results) if results else "немає результатів"
        remaining_block = "\n".join(f"- {s}" for s in remaining) if remaining else "кроків не залишилось"

        replan_prompt = (
            "Ти — вузол контролю (replanner) у Plan-and-Execute агенті.\n"
            f"Головна ціль: {state['goal']}\n"
            f"Поточний план ({len(plan)} кроків): {plan}\n"
            f"Виконано кроків: {step_idx} із {len(plan)}\n"
            f"Залишкові кроки:\n{remaining_block}\n"
            f"Кількість попередніх перепланувань: {replan_count} (максимум {MAX_REPLANS})\n\n"
            f"Зібрані результати:\n{results_block}\n\n"
            "Правила прийняття рішення:\n"
            "1. Якщо ще залишились невиконані важливі кроки і дані ще не повні — обери action='continue'.\n"
            "2. Якщо на попередньому кроці сталася помилка валідації, бракує конкретного розрахунку або "
            "потрібно уточнити залишкові кроки (і replan_count < максимуму) — обери action='replan' і задай updated_steps.\n"
            "3. Якщо ВСІ дані для повної відповіді на головну ціль вже зібрано (або кроків не залишилось і все є) — "
            "обери action='finish' і сформуй змістовну фінальну відповідь у полі final_answer з усіма цифрами й висновками."
        )

        decision: ReplanDecision = replanner_llm.invoke(replan_prompt)

        # Захист від зайвих перепланувань або некоректного 'continue', коли кроків не лишилося
        if decision.action == "replan" and (replan_count >= MAX_REPLANS or not decision.updated_steps):
            decision.action = "finish"
        if decision.action == "continue" and not remaining:
            decision.action = "finish"

        if verbose:
            print(f"[REPLANNER] action={decision.action} | {decision.reasoning}")

        if decision.action == "finish":
            final_text = decision.final_answer or "\n\n".join(results)
            return {
                "completed": True,
                "final_answer": final_text,
                "messages": [AIMessage(content=f"Фінальна відповідь:\n{final_text}")],
            }

        if decision.action == "replan" and decision.updated_steps:
            if verbose:
                print(f"  -> Нові залишкові кроки: {decision.updated_steps}")
            return {
                "plan": decision.updated_steps,
                "current_step": 0,
                "replan_count": replan_count + 1,
                "messages": [
                    AIMessage(
                        content=f"Перепланування ({decision.reasoning}). Нові кроки: {decision.updated_steps}"
                    )
                ],
            }

        # action == "continue"
        return {
            "messages": [AIMessage(content=f"Продовжуємо план: {decision.reasoning}")],
        }

    def should_continue(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        """Маршрутизація після replanner: завершення або наступний крок executor."""
        if state.get("completed") or state["current_step"] >= len(state["plan"]):
            return END
        return "executor"

    executor_node = (
        custom_executor_factory(executor_llm, active_tools, verbose)
        if custom_executor_factory is not None
        else default_executor_node
    )

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner",
        should_continue,
        {"executor": "executor", END: END},
    )

    return graph.compile(checkpointer=checkpointer)


def make_initial_state(query: str) -> PlanExecuteState:
    """Формує початковий стан для запуску графа."""
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "replan_count": 0,
        "final_answer": "",
    }


def open_sqlite_saver(db_path: str = DB_PATH) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Відкриває файлове підключення SQLite та ініціалізує SqliteSaver."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


# ==========================================
# ДЕМОНСТРАЦІЯ ЗАВДАНЬ 1, 2 І 3
# ==========================================

def run_demos() -> None:
    """
    Демонструє:
    1) Agentic RAG (тільки база знань);
    2) Тільки аналітичні інструменти (без RAG);
    3) Комбінований складний Plan-and-Execute (RAG + аналітика + перевірка квот/бонусів);
    4) Persistence через SqliteSaver: зупинка посередині плану, перезапуск процесу,
       відновлення за тим самим thread_id та перевірка незалежності різних thread_id.
    """
    # Очищаємо стару БД перед свіжим прогоном демо, щоб уникнути дублювання історії сесій
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn, saver = open_sqlite_saver(DB_PATH)
    app = build_plan_execute_graph(checkpointer=saver, verbose=True)

    # --- ДЕМО 1: AGENTIC RAG (тільки довідковий запит) ---
    print("=" * 75)
    print("ДЕМО 1 (Agentic RAG — довідковий запит, без аналітичних tools)")
    print("=" * 75)
    cfg_rag = {"configurable": {"thread_id": "demo-rag-only"}}
    res1 = app.invoke(
        make_initial_state(
            "Які цільові KPI маржинальності встановлено по категоріях та хто за правилами компанії "
            "погоджує повернення коштів на суму 12 000 USD?"
        ),
        config=cfg_rag,
    )
    print("\n--- Фінальна відповідь (Демо 1) ---\n" + res1["final_answer"])

    # --- ДЕМО 2: ТІЛЬКИ АНАЛІТИЧНІ TOOLS (без RAG) ---
    print("\n" + "=" * 75)
    print("ДЕМО 2 (Тільки аналітика даних — без search_knowledge)")
    print("=" * 75)
    cfg_data = {"configurable": {"thread_id": "demo-data-only"}}
    res2 = app.invoke(
        make_initial_state(
            "Порахуй сумарний прибуток (profit) по категоріях товарів і виведи топ-2 замовлення "
            "категорії Furniture за прибутком."
        ),
        config=cfg_data,
    )
    print("\n--- Фінальна відповідь (Демо 2) ---\n" + res2["final_answer"])

    # --- ДЕМО 3: КОМБІНОВАНИЙ PLAN-AND-EXECUTE (RAG + АНАЛІТИКА + АУДИТ) ---
    print("\n" + "=" * 75)
    print("ДЕМО 3 (Складний Plan-and-Execute: квоти з RAG + факт з даних + аномалії + бонуси)")
    print("=" * 75)
    cfg_combo = {"configurable": {"thread_id": "demo-combined-audit"}}
    res3 = app.invoke(
        make_initial_state(
            "Проведи аудит виконання регіональних квот за 2025 рік: дізнайся планові квоти та "
            "бонусну політику з бази знань, порахуй фактичну виручку та прибуток по регіонах, "
            "перевір виручку на аномалії методом Z-score (поріг 2.0) і вкажи, хто виконав план "
            "і чи впливає аномалія на ставку бонусу в Києві."
        ),
        config=cfg_combo,
    )
    print("\n--- Фінальна відповідь (Демо 3) ---\n" + res3["final_answer"])

    # --- ДЕМО 4: PERSISTENCE (ЗУПИНКА -> ПЕРЕЗАПУСК -> ВІДНОВЛЕННЯ) ---
    print("\n" + "=" * 75)
    print("ДЕМО 4 (Persistence: зупинка після 1-го кроку -> перезапуск -> відновлення)")
    print("=" * 75)
    cfg_recovery = {"configurable": {"thread_id": "demo-recovery-001"}}
    recovery_query = (
        "Порівняй фактичну маржинальність категорії Electronics із цільовим KPI з бази знань: "
        "спочатку дізнайся цільовий KPI з бази знань, потім порахуй сумарну виручку (revenue) "
        "та сумарний прибуток (profit) по Electronics і зроби висновок."
    )

    print("\n>>> Етап 4.1: Запуск сесії 'demo-recovery-001' і штучна зупинка після 1-го циклу executor->replanner")
    for event in app.stream(make_initial_state(recovery_query), config=cfg_recovery, stream_mode="updates"):
        node_name = next(iter(event.keys()))
        if node_name == "replanner":
            print(">>> [ІМІТАЦІЯ ЗБОЮ/ЗУПИНКИ] Перериваємо виконання посередині плану!")
            break

    # Закриваємо підключення до SQLite — повна імітація завершення процесу
    conn.close()

    print("\n>>> Етап 4.2: Імітація перезапуску програми (нове підключення до agent_state.db)")
    conn2, saver2 = open_sqlite_saver(DB_PATH)
    app2 = build_plan_execute_graph(checkpointer=saver2, verbose=True)

    saved_snapshot = app2.get_state(cfg_recovery)
    print(f"  Відновлено стан із '{DB_PATH}' для thread_id='demo-recovery-001':")
    print(f"  - Наступний вузол у черзі (next): {saved_snapshot.next}")
    print(f"  - Прогрес: виконано {saved_snapshot.values.get('current_step')} із {len(saved_snapshot.values.get('plan', []))} кроків")
    print(f"  - Збережений план: {saved_snapshot.values.get('plan')}")
    print(f"  - Збережено проміжних результатів: {len(saved_snapshot.values.get('results', []))}")

    print("\n>>> Етап 4.3: Продовження виконання з точки зупинки (app2.invoke(None, config))")
    res_recovered = app2.invoke(None, config=cfg_recovery)
    print("\n--- Фінальна відповідь після відновлення (Демо 4) ---\n" + res_recovered["final_answer"])

    # --- ПЕРЕВІРКА НЕЗАЛЕЖНОСТІ THREAD_ID ---
    print("\n" + "=" * 75)
    print("ПЕРЕВІРКА НЕЗАЛЕЖНОСТІ РІЗНИХ THREAD_ID У SQLITE")
    print("=" * 75)
    for tid in ["demo-rag-only", "demo-data-only", "demo-combined-audit", "demo-recovery-001"]:
        snap = app2.get_state({"configurable": {"thread_id": tid}})
        vals = snap.values
        print(
            f"- thread_id='{tid}' | completed={vals.get('completed')} | "
            f"кроків={vals.get('current_step')}/{len(vals.get('plan', []))} | "
            f"ціль='{vals.get('goal', '')[:70]}'"
        )

    conn2.close()
    print(f"\nУсі сесії збережено у '{DB_PATH}'.")


if __name__ == "__main__":
    run_demos()
