"""שלב ג' - הסכמה של הנתונים המובנים, והרצת שאילתות עליהם (בלי LLM).

סכמה = תיאור של אילו שדות יש לכל פריט ומה מותר לכתוב בהם.
BaseModel של Pydantic בודק את זה לבד: level="דחוף" ייכשל, כי מותר רק high/medium/low.

Item      = שורה אחת בטבלה (למשל החלטה אחת).
ItemQuery = מה מחפשים בטבלה. ה-LLM ממלא אותו לפי השאלה.
run_query = הסינון עצמו. קוד רגיל, ולכן תמיד מדויק.
"""
import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ITEMS_FILE = Path(__file__).parent / "data" / "items.json"

ItemType = Literal["decisions", "rules", "warnings", "changes", "tasks"]
Level = Literal["high", "medium", "low"]
Tool = Literal["claude_code", "cursor", "grok"]

# ביטויי זמן בשאלה: מספר, או מילה כמו "השבוע", "בחודש", "אתמול", "מאז"
TIME_PATTERN = re.compile(
    r"\d|שבוע|חודש|שנה|שנת|היום|אתמול|שלשום|ימים|אחרונ|לאחרונה|מאז|לפני|אחרי|תאריך"
)

ID_PREFIX = {
    "decisions": "dec",
    "rules": "rule",
    "warnings": "warn",
    "changes": "chg",
    "tasks": "task",
}


class Source(BaseModel):
    tool: str
    file: str
    anchor: str  # הכותרת שמעל הפריט
    line_range: tuple[int, int]


class Item(BaseModel):
    """פריט אחד שחולץ מהתיעוד."""

    id: str
    type: ItemType
    title: str
    summary: str
    tags: list[str] = []
    level: Level | None = None  # חומרה של אזהרה, או עדיפות של משימה
    observed_at: date  # התאריך שכתוב בתיעוד, ואם אין - תאריך הקובץ
    source: Source


class ItemQuery(BaseModel):
    """השאילתה שה-LLM בונה מתוך השאלה. תנאי ריק לא מסנן."""

    types: list[ItemType] = Field(default=[], description="סוגי הפריטים המבוקשים")
    keywords: list[str] = Field(
        default=[],
        description="מילות נושא, רק אם השאלה על נושא מסוים. מספיק שאחת מהן מופיעה בפריט",
    )
    level: Level | None = Field(
        default=None, description="חומרה או עדיפות, רק אם השאלה מבקשת"
    )
    tool: Tool | None = Field(
        default=None, description="הכלי שכתב את התיעוד, רק אם השאלה מזכירה אותו"
    )
    date_from: date | None = Field(default=None, description="מתאריך, כולל")
    date_to: date | None = Field(default=None, description="עד תאריך, כולל")
    wants_all: bool = Field(
        default=True,
        description="true כשמבקשים רשימה, false כשמבקשים רק מה עדכני או בתוקף",
    )


def drop_invented_dates(query: ItemQuery, question: str) -> ItemQuery:
    """מוחק תנאי תאריך שה-LLM הוסיף מעצמו.

    זה קרה באמת: על "תן לי את כל ההחלטות" הוא סינן רק את השבוע האחרון, והתשובה
    הייתה חסרה בלי שום סימן. לכן בודקים בקוד שיש בשאלה ביטוי של זמן.
    """
    if TIME_PATTERN.search(question):
        return query
    return query.model_copy(update={"date_from": None, "date_to": None})


def load_items() -> list[Item]:
    """מחזיר רשימה ריקה אם עוד לא חולצו נתונים."""
    if not ITEMS_FILE.is_file():
        return []
    data = json.loads(ITEMS_FILE.read_text(encoding="utf-8"))
    return [Item(**item) for group in data["items"].values() for item in group]


def run_query(items: list[Item], query: ItemQuery) -> list[Item]:
    """מסנן לפי כל התנאים, ומחזיר מהחדש לישן."""
    keywords = [word.strip().casefold() for word in query.keywords if word.strip()]

    def matches(item: Item) -> bool:
        # פריט נשאר רק אם הוא עומד בכל התנאים. "not query.x or" אומר:
        # אם לא ביקשו את התנאי הזה, הוא לא מפריע
        text = " ".join(
            [item.title, item.summary, item.source.anchor, *item.tags]
        ).casefold()
        return (
            (not query.types or item.type in query.types)
            and (not keywords or any(word in text for word in keywords))
            and (not query.level or item.level == query.level)
            and (not query.tool or item.source.tool == query.tool)
            and (not query.date_from or item.observed_at >= query.date_from)
            and (not query.date_to or item.observed_at <= query.date_to)
        )

    return sorted(filter(matches, items), key=lambda i: i.observed_at, reverse=True)
