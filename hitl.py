"""
Завдання 4: Human-in-the-Loop (HITL) для Plan-and-Execute агента.
Перед викликом ризикового інструменту (process_order_refund) граф зупиняється
через interrupt(), зберігає стан у SqliteSaver (agent_state.db) і чекає рішення
оператора через Command(resume=...): approve, reject або modify.
"""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command, interrupt

from plan_execute import (
    DB_PATH,
    PLAN_EXECUTE_TOOLS,
    PlanExecuteState,
    build_plan_execute_graph,
    make_initial_state,
    open_sqlite_saver,
)
from tools import REFUND_LOG, RISKY_TOOL_NAMES, RISKY_TOOLS

# Повний набір інструментів для HITL-режиму: аналітика + Agentic RAG + ризиковий tool
HITL_TOOLS = [*PLAN_EXECUTE_TOOLS, *RISKY_TOOLS]


def make_hitl_executor(executor_llm: Any, active_tools: list[Any], verbose: bool = True):
    """Фабрика вузла executor із перехопленням ризикових інструментів через interrupt()."""
    tools_by_name = {t.name: t for t in active_tools}

    def executor_with_hitl(state: PlanExecuteState) -> dict[str, Any]:
        step_idx = state["current_step"]
        plan = state["plan"]

        if step_idx >= len(plan):
            return {"completed": True}

        current_task = plan[step_idx]
        prev_results = "\n".join(state["results"]) if state["results"] else "ще немає"

        user_query = next(
            (str(m.content) for m in state["messages"] if isinstance(m, HumanMessage)),
            state["goal"],
        )
        exec_prompt = (
            f"Оригінальний запит користувача: {user_query}\n"
            f"Головна ціль: {state['goal']}\n"
            f"Поточний крок ({step_idx + 1}/{len(plan)}): {current_task}\n"
            f"Попередні результати:\n{prev_results}\n\n"
            "Виконай ТІЛЬКИ поточний крок, викликавши потрібний інструмент із точними параметрами із запиту. "
            "Якщо крок передбачає оформлення повернення коштів — обов'язково виклич 'process_order_refund'."
        )

        response = executor_llm.invoke(exec_prompt)
        tool_calls = getattr(response, "tool_calls", None) or []

        outputs: list[str] = []
        called_names: list[str] = []

        if tool_calls:
            for tc in tool_calls:
                t_name = tc["name"]
                t_args = dict(tc.get("args", {}))
                called_names.append(t_name)
                tool_fn = tools_by_name.get(t_name)

                if tool_fn is None:
                    outputs.append(f"{t_name}: помилка — інструмент не знайдено.")
                    continue

                # --- ПЕРЕВІРКА НА РИЗИКОВУ ДІЮ (HITL) ---
                if t_name in RISKY_TOOL_NAMES:
                    approval = interrupt(
                        {
                            "action": t_name,
                            "args": t_args,
                            "step": f"{step_idx + 1}/{len(plan)}: {current_task}",
                            "message": (
                                f"Підтвердіть ризикову фінансову дію '{t_name}' "
                                f"з параметрами {t_args}. "
                                "Доступні рішення: approve / reject / modify."
                            ),
                        }
                    )

                    decision = (
                        approval.get("decision", "reject")
                        if isinstance(approval, dict)
                        else "reject"
                    )
                    if isinstance(approval, dict) and approval.get("approved") is True:
                        decision = "approve"

                    if decision == "approve":
                        try:
                            tool_res = tool_fn.invoke(t_args)
                            outputs.append(
                                f"[HITL: APPROVED] {t_name}({t_args}) ->\n{tool_res}\n"
                                "Операцію повернення вже остаточно виконано — "
                                "повторно викликати process_order_refund заборонено, завершуйте задачу."
                            )
                        except Exception as exc:
                            outputs.append(f"[HITL: APPROVED, але помилка] {t_name}: {exc}")

                    elif decision == "modify":
                        modified_args = approval.get("modified_args", {})
                        final_args = {**t_args, **modified_args}
                        note = approval.get("reason", "Параметри змінено оператором")
                        try:
                            tool_res = tool_fn.invoke(final_args)
                            outputs.append(
                                f"[HITL: MODIFIED ({note})] "
                                f"Початкові аргументи={t_args} -> Оновлені={final_args} ->\n{tool_res}\n"
                                "Операцію повернення вже остаточно виконано з оновленими параметрами оператора — "
                                "повторно викликати process_order_refund заборонено, завершуйте задачу."
                            )
                        except Exception as exc:
                            outputs.append(f"[HITL: MODIFIED, але помилка валідації] {t_name}: {exc}")

                    else:
                        reason = (
                            approval.get("reason", "Відхилено без вказання причини")
                            if isinstance(approval, dict)
                            else "Відхилено оператором"
                        )
                        outputs.append(
                            f"[HITL: REJECTED] Виконання '{t_name}({t_args})' ВІДХИЛЕНО оператором. "
                            f"Причина: {reason}. "
                            "Повторна спроба заборонена — завершіть задачу з повідомленням про скасування."
                        )
                    continue

                # --- ЗВИЧАЙНІ (БЕЗПЕЧНІ) ІНСТРУМЕНТИ ---
                try:
                    tool_res = tool_fn.invoke(t_args)
                    outputs.append(f"{t_name}({t_args}) ->\n{tool_res}")
                except Exception as exc:
                    outputs.append(f"{t_name}({t_args}) -> ПОМИЛКА: {exc}")

            step_result = "\n\n".join(outputs)
        else:
            step_result = str(response.content)

        entry = f"Крок {step_idx + 1} [{current_task}] (tools={called_names}):\n{step_result}"
        if verbose:
            preview = step_result.replace("\n", " ")[:200]
            print(f"[EXECUTOR/HITL] Крок {step_idx + 1}/{len(plan)} | tools={called_names} -> {preview}...")

        return {
            "current_step": step_idx + 1,
            "results": [*state["results"], entry],
            "messages": [AIMessage(content=entry)],
        }

    return executor_with_hitl


def extract_interrupt_payload(snapshot: Any) -> Any:
    """Повертає payload активного interrupt() зі стану графа або None."""
    for task in getattr(snapshot, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            return interrupts[0].value
    return None


def run_hitl_scenario(
    app: Any,
    thread_id: str,
    title: str,
    query: str,
    human_decision: dict[str, Any],
) -> None:
    """Проганяє один HITL-сценарій: запуск -> пауза на interrupt() -> рішення людини -> resume."""
    print("\n" + "=" * 75)
    print(f"СЦЕНАРІЙ HITL: {title} (thread_id='{thread_id}')")
    print("=" * 75)

    config = {"configurable": {"thread_id": thread_id}}

    # 1. Перший запуск — граф має зупинитися перед викликом process_order_refund
    app.invoke(make_initial_state(query), config=config)

    snapshot = app.get_state(config)
    payload = extract_interrupt_payload(snapshot)

    if payload is None:
        print("⚠️ Увага: граф завершився без спрацювання interrupt().")
        print("Фінальна відповідь:", snapshot.values.get("final_answer"))
        return

    print("\n>>> [ПАУЗА НА INTERRUPT] Граф зупинено та збережено у SQLite:")
    print(f"  - Наступний вузол (next): {snapshot.next}")
    print(f"  - Ризикова дія: {payload.get('action')}")
    print(f"  - Запропоновані параметри: {payload.get('args')}")
    print(f"  - Повідомлення оператору: {payload.get('message')}")

    # 2. Відновлення через Command(resume=...) із рішенням людини
    print(f"\n>>> [РІШЕННЯ ОПЕРАТОРА] Передаємо Command(resume={human_decision})")
    final_state = app.invoke(Command(resume=human_decision), config=config)

    print(f"\n--- Фінальна відповідь ({title}) ---")
    print(final_state.get("final_answer", ""))


def run_all_hitl_demos() -> None:
    """Запускає всі 3 сценарії HITL (approve, reject, modify) поверх agent_state.db."""
    REFUND_LOG.clear()
    conn, saver = open_sqlite_saver(DB_PATH)

    app_hitl = build_plan_execute_graph(
        tools=HITL_TOOLS,
        checkpointer=saver,
        custom_executor_factory=make_hitl_executor,
        verbose=True,
    )

    # 1. APPROVE: підтвердити та виконати
    run_hitl_scenario(
        app=app_hitl,
        thread_id="hitl-approve",
        title="APPROVE (підтвердження)",
        query=(
            "Перевір правила погодження повернень у базі знань і оформи повернення коштів "
            "за замовленням ORD-1005 на суму 3000 USD з причиною 'Часткове пошкодження стільниці при доставці'."
        ),
        human_decision={"decision": "approve"},
    )

    # 2. REJECT: відхилити без виконання
    run_hitl_scenario(
        app=app_hitl,
        thread_id="hitl-reject",
        title="REJECT (відхилення)",
        query=(
            "Оформи повернення коштів за замовленням ORD-1009 на суму 50000 USD "
            "з причиною 'Усний запит клієнта без акту звірки'."
        ),
        human_decision={
            "decision": "reject",
            "reason": "За політикою компанії повернення понад 25 000 USD потребує письмового акту звірки та підпису CFO.",
        },
    )

    # 3. MODIFY: змінити параметри та виконати
    run_hitl_scenario(
        app=app_hitl,
        thread_id="hitl-modify",
        title="MODIFY (зміна параметрів)",
        query=(
            "Оформи повернення коштів за замовленням ORD-1001 на суму 12000 USD "
            "з причиною 'Коригування вартості партії ноутбуків'."
        ),
        human_decision={
            "decision": "modify",
            "modified_args": {
                "refund_amount": 4500.0,
                "reason": "Погоджено часткову компенсацію 4500 USD у межах ліміту старшого аналітика",
            },
            "reason": "Знижено суму до ліміту 5000 USD без залучення фінменеджера",
        },
    )

    # Підсумкова перевірка журналу фактично проведених повернень
    print("\n" + "=" * 75)
    print("ПІДСУМКОВИЙ ЖУРНАЛ ПРОВЕДЕНИХ ПОВЕРНЕНЬ (REFUND_LOG)")
    print("=" * 75)
    for idx, rec in enumerate(REFUND_LOG, 1):
        print(
            f"{idx}. {rec['order_id']} ({rec['product']}, {rec['region']}) | "
            f"сума={rec['refund_amount']} USD | причина='{rec['reason']}'"
        )

    assert len(REFUND_LOG) == 2, f"Очікувалося 2 виконані повернення (approve + modify), отримано {len(REFUND_LOG)}"
    assert REFUND_LOG[0]["order_id"] == "ORD-1005" and REFUND_LOG[0]["refund_amount"] == 3000.0
    assert REFUND_LOG[1]["order_id"] == "ORD-1001" and REFUND_LOG[1]["refund_amount"] == 4500.0
    print("\n[PASS] Усі 3 сценарії HITL (approve, reject, modify) відпрацювали коректно!")

    conn.close()


if __name__ == "__main__":
    run_all_hitl_demos()
