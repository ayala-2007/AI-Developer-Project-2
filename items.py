"""Schema of the structured items, and the filters that run on them."""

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
    anchor: str
    line_range: tuple[int, int]


class Item(BaseModel):
    id: str
    type: ItemType
    title: str
    summary: str
    tags: list[str] = []
    level: Level | None = None
    observed_at: date
    source: Source


class ItemQuery(BaseModel):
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
    if TIME_PATTERN.search(question):
        return query
    return query.model_copy(update={"date_from": None, "date_to": None})


def load_items() -> list[Item]:
    if not ITEMS_FILE.is_file():
        return []
    data = json.loads(ITEMS_FILE.read_text(encoding="utf-8"))
    return [Item(**item) for group in data["items"].values() for item in group]


def run_query(items: list[Item], query: ItemQuery) -> list[Item]:
    keywords = [word.strip().casefold() for word in query.keywords if word.strip()]

    def matches(item: Item) -> bool:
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
