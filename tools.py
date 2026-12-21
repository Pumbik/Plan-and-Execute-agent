"""
Інструменти (tools) для Plan-and-Execute агента аналітика даних:
- 4 аналітичні інструменти (перевикористані з ДЗ1) з Pydantic v2 валідацією;
- 1 ризиковий інструмент (process_order_refund) для демонстрації Human-in-the-Loop (HITL).
"""

from typing import Optional
import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

# ==========================================
# ВБУДОВАНИЙ ДАТАСЕТ ПРОДАЖІВ (E-COMMERCE / B2B)
# ==========================================

SALES_DATA = [
    {"order_id": "ORD-1001", "month": "2025-01", "region": "Kyiv", "category": "Electronics", "product": "Laptop Pro", "segment": "B2B", "revenue": 24000.0, "cost": 16500.0, "units": 12},
    {"order_id": "ORD-1002", "month": "2025-01", "region": "Lviv", "category": "Furniture", "product": "Ergo Chair", "segment": "B2C", "revenue": 8500.0, "cost": 5100.0, "units": 17},
    {"order_id": "ORD-1003", "month": "2025-01", "region": "Odesa", "category": "Office Supplies", "product": "Printer Ink", "segment": "B2C", "revenue": 4200.0, "cost": 2100.0, "units": 60},
    {"order_id": "ORD-1004", "month": "2025-01", "region": "Dnipro", "category": "Electronics", "product": "Monitor 27", "segment": "B2B", "revenue": 15600.0, "cost": 10800.0, "units": 26},
    {"order_id": "ORD-1005", "month": "2025-02", "region": "Kyiv", "category": "Furniture", "product": "Standing Desk", "segment": "B2B", "revenue": 19200.0, "cost": 12000.0, "units": 16},
    {"order_id": "ORD-1006", "month": "2025-02", "region": "Lviv", "category": "Electronics", "product": "Laptop Pro", "segment": "B2B", "revenue": 18000.0, "cost": 12400.0, "units": 9},
    {"order_id": "ORD-1007", "month": "2025-02", "region": "Odesa", "category": "Furniture", "product": "Ergo Chair", "segment": "B2C", "revenue": 7000.0, "cost": 4200.0, "units": 14},
    {"order_id": "ORD-1008", "month": "2025-02", "region": "Dnipro", "category": "Office Supplies", "product": "Paper Pack", "segment": "B2B", "revenue": 5400.0, "cost": 2900.0, "units": 180},
    {"order_id": "ORD-1009", "month": "2025-03", "region": "Kyiv", "category": "Electronics", "product": "Server Rack", "segment": "B2B", "revenue": 98000.0, "cost": 61000.0, "units": 4},
    {"order_id": "ORD-1010", "month": "2025-03", "region": "Lviv", "category": "Office Supplies", "product": "Printer Ink", "segment": "B2C", "revenue": 4900.0, "cost": 2450.0, "units": 70},
    {"order_id": "ORD-1011", "month": "2025-03", "region": "Odesa", "category": "Electronics", "product": "Monitor 27", "segment": "B2B", "revenue": 14400.0, "cost": 9900.0, "units": 24},
    {"order_id": "ORD-1012", "month": "2025-03", "region": "Dnipro", "category": "Furniture", "product": "Standing Desk", "segment": "B2C", "revenue": 10800.0, "cost": 6900.0, "units": 9},
    {"order_id": "ORD-1013", "month": "2025-04", "region": "Kyiv", "category": "Office Supplies", "product": "Paper Pack", "segment": "B2B", "revenue": 6300.0, "cost": 3200.0, "units": 210},
    {"order_id": "ORD-1014", "month": "2025-04", "region": "Lviv", "category": "Furniture", "product": "Standing Desk", "segment": "B2B", "revenue": 15600.0, "cost": 9800.0, "units": 13},
    {"order_id": "ORD-1015", "month": "2025-04", "region": "Odesa", "category": "Electronics", "product": "Laptop Pro", "segment": "B2C", "revenue": 12000.0, "cost": 8200.0, "units": 6},
    {"order_id": "ORD-1016", "month": "2025-04", "region": "Dnipro", "category": "Electronics", "product": "Monitor 27", "segment": "B2C", "revenue": 9000.0, "cost": 6100.0, "units": 15},
]

SALES_DF = pd.DataFrame(SALES_DATA)
SALES_DF["profit"] = SALES_DF["revenue"] - SALES_DF["cost"]

NUMERIC_COLUMNS = {"revenue", "cost", "profit", "units"}
CATEGORICAL_COLUMNS = {"month", "region", "category", "product", "segment"}
ALLOWED_REGIONS = set(SALES_DF["region"].unique())
ALLOWED_CATEGORIES = set(SALES_DF["category"].unique())
ALLOWED_ORDER_IDS = set(SALES_DF["order_id"].unique())
ALLOWED_METRICS = {"sum", "mean", "median", "min", "max", "std", "count"}
ALLOWED_AGG_FUNCS = {"sum", "mean", "count", "min", "max"}

# Журнал виконаних повернень (для перевірки в тестах HITL)
REFUND_LOG: list[dict] = []


# ==========================================
# 1. TOOL: БАЗОВА СТАТИСТИКА
# ==========================================

class SummaryStatsInput(BaseModel):
    """Параметри розрахунку описової статистики."""

    model_config = ConfigDict(str_strip_whitespace=True)

    column: str = Field(
        description="Числова колонка: 'revenue', 'cost', 'profit' або 'units'."
    )
    metrics: list[str] = Field(
        default=["sum", "mean", "median", "min", "max", "count"],
        description="Список метрик: sum, mean, median, min, max, std, count."
    )
    region: Optional[str] = Field(
        default=None,
        description="Опціональний фільтр за регіоном: 'Kyiv', 'Lviv', 'Odesa', 'Dnipro'."
    )
    category: Optional[str] = Field(
        default=None,
        description="Опціональний фільтр за категорією: 'Electronics', 'Furniture', 'Office Supplies'."
    )

    @field_validator("column")
    @classmethod
    def validate_column(cls, v: str) -> str:
        col = v.lower()
        if col not in NUMERIC_COLUMNS:
            raise ValueError(f"Невідома колонка '{v}'. Доступні: {sorted(NUMERIC_COLUMNS)}")
        return col

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("Список метрик не може бути порожнім.")
        normalized = [m.strip().lower() for m in v]
        invalid = [m for m in normalized if m not in ALLOWED_METRICS]
        if invalid:
            raise ValueError(f"Непідтримувані метрики: {invalid}. Доступні: {sorted(ALLOWED_METRICS)}")
        return normalized

    @field_validator("region")
    @classmethod
    def validate_region(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_REGIONS:
            raise ValueError(f"Невідомий регіон '{v}'. Доступні: {sorted(ALLOWED_REGIONS)}")
        return v

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_CATEGORIES:
            raise ValueError(f"Невідома категорія '{v}'. Доступні: {sorted(ALLOWED_CATEGORIES)}")
        return v


@tool(args_schema=SummaryStatsInput)
def get_summary_stats(
    column: str,
    metrics: list[str] = ["sum", "mean", "median", "min", "max", "count"],
    region: Optional[str] = None,
    category: Optional[str] = None,
) -> str:
    """Розраховує базову статистику для числової колонки датасету продажів.

    Використовуйте для обчислення суми, середнього, медіани, мінімуму, максимуму,
    стандартного відхилення або кількості записів (з опціональними фільтрами).
    НЕ використовуйте для пошуку правил, політик або нормативів компанії.
    """
    df = SALES_DF.copy()
    filters = []
    if region:
        df = df[df["region"] == region]
        filters.append(f"region={region}")
    if category:
        df = df[df["category"] == category]
        filters.append(f"category={category}")

    if df.empty:
        return f"Записів за фільтрами ({', '.join(filters)}) не знайдено."

    series = df[column]
    calc = {
        "sum": round(float(series.sum()), 2),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
        "std": round(float(series.std(ddof=1)), 2) if len(series) > 1 else 0.0,
        "count": int(series.count()),
    }
    filter_label = ", ".join(filters) if filters else "весь датасет"
    lines = [f"Статистика для '{column}' ({filter_label}):"]
    for m in metrics:
        lines.append(f"- {m}: {calc[m]}")
    return "\n".join(lines)


# ==========================================
# 2. TOOL: ГРУПУВАННЯ ТА АГРЕГАЦІЯ
# ==========================================

class GroupAggregateInput(BaseModel):
    """Параметри групування та агрегації."""

    model_config = ConfigDict(str_strip_whitespace=True)

    group_by: str = Field(
        description="Категоріальна колонка: 'month', 'region', 'category', 'product', 'segment'."
    )
    metric_column: str = Field(
        description="Числова колонка: 'revenue', 'cost', 'profit', 'units'."
    )
    agg_func: str = Field(
        default="sum",
        description="Функція агрегації: 'sum', 'mean', 'count', 'min', 'max'."
    )
    top_n: int = Field(
        default=5,
        description="Кількість верхніх груп у результаті (1-20)."
    )

    @field_validator("group_by")
    @classmethod
    def validate_group_by(cls, v: str) -> str:
        col = v.lower()
        if col not in CATEGORICAL_COLUMNS:
            raise ValueError(f"Неможливо згрупувати за '{v}'. Доступні: {sorted(CATEGORICAL_COLUMNS)}")
        return col

    @field_validator("metric_column")
    @classmethod
    def validate_metric_column(cls, v: str) -> str:
        col = v.lower()
        if col not in NUMERIC_COLUMNS:
            raise ValueError(f"Невідома колонка '{v}'. Доступні: {sorted(NUMERIC_COLUMNS)}")
        return col

    @field_validator("agg_func")
    @classmethod
    def validate_agg_func(cls, v: str) -> str:
        fn = v.lower()
        if fn not in ALLOWED_AGG_FUNCS:
            raise ValueError(f"Непідтримувана агрегація '{v}'. Доступні: {sorted(ALLOWED_AGG_FUNCS)}")
        return fn

    @field_validator("top_n")
    @classmethod
    def validate_top_n(cls, v: int) -> int:
        if not 1 <= v <= 20:
            raise ValueError("top_n має бути від 1 до 20.")
        return v


@tool(args_schema=GroupAggregateInput)
def group_and_aggregate(
    group_by: str,
    metric_column: str,
    agg_func: str = "sum",
    top_n: int = 5,
) -> str:
    """Групує продажі за категоріальною колонкою та обчислює агреговану метрику.

    Використовуйте для порівняння регіонів, категорій, місяців, продуктів або сегментів
    між собою (аналог SQL GROUP BY + ORDER BY DESC).
    """
    grouped = (
        SALES_DF.groupby(group_by)[metric_column]
        .agg(agg_func)
        .sort_values(ascending=False)
        .head(top_n)
    )
    lines = [f"Агрегація {agg_func}({metric_column}) за '{group_by}' (топ-{len(grouped)}):"]
    for rank, (key, val) in enumerate(grouped.items(), 1):
        lines.append(f"{rank}. {key}: {round(float(val), 2)}")
    return "\n".join(lines)


# ==========================================
# 3. TOOL: ФІЛЬТРАЦІЯ ТА РАНЖУВАННЯ ЗАМОВЛЕНЬ
# ==========================================

class FilterRankInput(BaseModel):
    """Параметри фільтрації та вибірки конкретних замовлень."""

    model_config = ConfigDict(str_strip_whitespace=True)

    region: Optional[str] = Field(default=None, description="Регіон: 'Kyiv', 'Lviv', 'Odesa', 'Dnipro'.")
    category: Optional[str] = Field(default=None, description="Категорія: 'Electronics', 'Furniture', 'Office Supplies'.")
    min_revenue: Optional[float] = Field(default=None, description="Мінімальна виручка (>= 0).")
    max_revenue: Optional[float] = Field(default=None, description="Максимальна виручка (>= min_revenue).")
    sort_by: str = Field(default="revenue", description="Колонка сортування: 'revenue', 'cost', 'profit', 'units'.")
    sort_order: str = Field(default="desc", description="Напрям: 'desc' або 'asc'.")
    top_n: int = Field(default=5, description="Кількість записів (1-20).")

    @field_validator("region")
    @classmethod
    def validate_region(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_REGIONS:
            raise ValueError(f"Невідомий регіон '{v}'. Доступні: {sorted(ALLOWED_REGIONS)}")
        return v

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_CATEGORIES:
            raise ValueError(f"Невідома категорія '{v}'. Доступні: {sorted(ALLOWED_CATEGORIES)}")
        return v

    @field_validator("min_revenue", "max_revenue")
    @classmethod
    def validate_non_negative(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v < 0:
            raise ValueError("Виручка не може бути від'ємною.")
        return v

    @field_validator("sort_by")
    @classmethod
    def validate_sort_by(cls, v: str) -> str:
        col = v.lower()
        if col not in NUMERIC_COLUMNS:
            raise ValueError(f"Невідома колонка '{v}'. Доступні: {sorted(NUMERIC_COLUMNS)}")
        return col

    @field_validator("sort_order")
    @classmethod
    def validate_sort_order(cls, v: str) -> str:
        order = v.lower()
        if order not in {"asc", "desc"}:
            raise ValueError("sort_order має бути 'asc' або 'desc'.")
        return order

    @field_validator("top_n")
    @classmethod
    def validate_top_n(cls, v: int) -> int:
        if not 1 <= v <= 20:
            raise ValueError("top_n має бути від 1 до 20.")
        return v

    @model_validator(mode="after")
    def validate_revenue_bounds(self) -> "FilterRankInput":
        if self.min_revenue is not None and self.max_revenue is not None and self.min_revenue > self.max_revenue:
            raise ValueError("min_revenue не може перевищувати max_revenue.")
        return self


@tool(args_schema=FilterRankInput)
def filter_and_rank_records(
    region: Optional[str] = None,
    category: Optional[str] = None,
    min_revenue: Optional[float] = None,
    max_revenue: Optional[float] = None,
    sort_by: str = "revenue",
    sort_order: str = "desc",
    top_n: int = 5,
) -> str:
    """Фільтрує окремі замовлення та повертає відсортований список топ-записів.

    Використовуйте, коли потрібні конкретні order_id, деталі найбільших/найменших угод
    або вибірка за регіоном, категорією чи сумою виручки.
    """
    df = SALES_DF.copy()
    if region:
        df = df[df["region"] == region]
    if category:
        df = df[df["category"] == category]
    if min_revenue is not None:
        df = df[df["revenue"] >= min_revenue]
    if max_revenue is not None:
        df = df[df["revenue"] <= max_revenue]

    if df.empty:
        return "За вказаними критеріями замовлень не знайдено."

    df_sorted = df.sort_values(by=sort_by, ascending=(sort_order == "asc")).head(top_n)
    lines = [f"Знайдено замовлень: {len(df)} (топ-{len(df_sorted)}, сортування {sort_by} {sort_order}):"]
    for _, row in df_sorted.iterrows():
        lines.append(
            f"- {row['order_id']} | {row['month']} | {row['region']} | {row['category']} | "
            f"{row['product']} ({row['segment']}) | revenue={row['revenue']}, profit={row['profit']}, units={row['units']}"
        )
    return "\n".join(lines)


# ==========================================
# 4. TOOL: ДЕТЕКЦІЯ СТАТИСТИЧНИХ АНОМАЛІЙ
# ==========================================

class AnomalyDetectionInput(BaseModel):
    """Параметри пошуку статистичних викидів."""

    model_config = ConfigDict(str_strip_whitespace=True)

    column: str = Field(description="Числова колонка: 'revenue', 'cost', 'profit', 'units'.")
    method: str = Field(default="zscore", description="Метод: 'zscore' або 'iqr'.")
    threshold: float = Field(default=2.0, description="Поріг чутливості у межах (0.5; 5.0].")

    @field_validator("column")
    @classmethod
    def validate_column(cls, v: str) -> str:
        col = v.lower()
        if col not in NUMERIC_COLUMNS:
            raise ValueError(f"Невідома колонка '{v}'. Доступні: {sorted(NUMERIC_COLUMNS)}")
        return col

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        m = v.lower()
        if m not in {"zscore", "iqr"}:
            raise ValueError("Метод має бути 'zscore' або 'iqr'.")
        return m

    @field_validator("threshold")
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        if not (0.5 < v <= 5.0):
            raise ValueError("Поріг threshold має бути в діапазоні (0.5, 5.0].")
        return v


@tool(args_schema=AnomalyDetectionInput)
def detect_anomalies(column: str, method: str = "zscore", threshold: float = 2.0) -> str:
    """Виявляє статистичні аномалії (викиди) у числовій колонці датасету.

    Використовуйте для аудиту даних і пошуку підозріло великих або нетипових замовлень
    методами Z-score або IQR.
    """
    series = SALES_DF[column]
    if method == "zscore":
        mean_val = series.mean()
        std_val = series.std(ddof=1)
        if std_val == 0:
            return f"У колонці '{column}' нульове стандартне відхилення — аномалій немає."
        z_scores = (series - mean_val).abs() / std_val
        mask = z_scores > threshold
        details = f"mean={mean_val:.2f}, std={std_val:.2f}, threshold={threshold}"
    else:
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        mask = (series < lower) | (series > upper)
        details = f"Q1={q1:.2f}, Q3={q3:.2f}, межі=[{lower:.2f}; {upper:.2f}]"

    anomalies = SALES_DF[mask]
    if anomalies.empty:
        return f"Аномалій у '{column}' методом {method} ({details}) не виявлено."

    lines = [f"Виявлено аномалій у '{column}' методом {method} ({details}): {len(anomalies)}"]
    for idx, row in anomalies.iterrows():
        extra = f" | z={z_scores.loc[idx]:.2f}" if method == "zscore" else ""
        lines.append(
            f"- {row['order_id']} | {row['month']} | {row['region']} | {row['product']} | "
            f"{column}={row[column]}{extra}"
        )
    return "\n".join(lines)


# ==========================================
# 5. РИЗИКОВИЙ TOOL (ДЛЯ HITL / ЗАВДАННЯ 4)
# ==========================================

class OrderRefundInput(BaseModel):
    """Параметри для незворотної фінансової операції повернення коштів за замовленням."""

    model_config = ConfigDict(str_strip_whitespace=True)

    order_id: str = Field(
        description="Ідентифікатор замовлення з датасету (наприклад, 'ORD-1009')."
    )
    refund_amount: float = Field(
        description="Сума повернення / кредит-ноти у USD (> 0 і не більше виручки замовлення)."
    )
    reason: str = Field(
        description="Обґрунтування повернення або коригування (мінімум 5 символів)."
    )

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: str) -> str:
        oid = v.upper()
        if oid not in ALLOWED_ORDER_IDS:
            raise ValueError(f"Замовлення '{v}' не знайдено в датасеті.")
        return oid

    @field_validator("refund_amount")
    @classmethod
    def validate_refund_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Сума повернення має бути більшою за 0.")
        return round(v, 2)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, v: str) -> str:
        if len(v) < 5:
            raise ValueError("Причина повернення має містити щонайменше 5 символів.")
        return v

    @model_validator(mode="after")
    def validate_amount_not_exceeds_revenue(self) -> "OrderRefundInput":
        order_row = SALES_DF[SALES_DF["order_id"] == self.order_id].iloc[0]
        max_rev = float(order_row["revenue"])
        if self.refund_amount > max_rev:
            raise ValueError(
                f"Сума повернення ({self.refund_amount}) перевищує виручку замовлення "
                f"{self.order_id} ({max_rev})."
            )
        return self


@tool(args_schema=OrderRefundInput)
def process_order_refund(order_id: str, refund_amount: float, reason: str) -> str:
    """Оформлює повернення коштів (кредит-ноту) за конкретним замовленням.

    РИЗИКОВА НЕЗВОРОТНА ФІНАНСОВА ДІЯ — потребує підтвердження людини (HITL)!
    Використовуйте тільки тоді, коли користувач прямо просить оформити повернення,
    компенсацію або фінансове коригування конкретного замовлення.

    Args:
        order_id: Номер замовлення (наприклад, 'ORD-1009').
        refund_amount: Сума повернення у USD.
        reason: Причина фінансового коригування.

    Returns:
        Підтвердження проведеної транзакції з деталями.
    """
    order_row = SALES_DF[SALES_DF["order_id"] == order_id].iloc[0]
    record = {
        "order_id": order_id,
        "region": order_row["region"],
        "product": order_row["product"],
        "original_revenue": float(order_row["revenue"]),
        "refund_amount": refund_amount,
        "reason": reason,
    }
    REFUND_LOG.append(record)
    return (
        f"ПОВЕРНЕННЯ ВИКОНАНО: замовлення {order_id} ({order_row['product']}, {order_row['region']}), "
        f"сума повернення = {refund_amount} USD із {order_row['revenue']} USD. Причина: {reason}."
    )


# Групи інструментів для підключення в граф
SAFE_DATA_TOOLS = [
    get_summary_stats,
    group_and_aggregate,
    filter_and_rank_records,
    detect_anomalies,
]
RISKY_TOOLS = [process_order_refund]
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}


if __name__ == "__main__":
    print("=== Швидка перевірка tools.py ===")
    print(get_summary_stats.invoke({"column": "revenue", "metrics": ["sum", "mean"]}))
    print(process_order_refund.invoke({"order_id": "ORD-1001", "refund_amount": 2000.0, "reason": "Тестове коригування рахунку"}))
    try:
        OrderRefundInput(order_id="ORD-1001", refund_amount=999999.0, reason="Завелика сума")
        raise AssertionError("Мала спрацювати помилка валідації!")
    except ValidationError as err:
        print(f"[PASS] Валідація process_order_refund працює: {err.errors()[0]['msg']}")
