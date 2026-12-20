"""Extract structured items from the docs into data/items.json."""

import hashlib
import json
import re
from datetime import date, datetime

from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel, Field

import config
from items import ID_PREFIX, ITEMS_FILE, Item, ItemType, Level, Source

SCHEMA_VERSION = "1.0"
BATCH_CHARS = 3000
ATTEMPTS = 3
DATE_PATTERN = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")

TYPES_BY_FILE = {
    "decisions.md": ["decisions"],
    "rules.md": ["rules"],
    "warnings.md": ["warnings"],
    "changelog.md": ["changes"],
    "plan.md": ["tasks", "rules"],
    "spec.md": [],
}
ALL_TYPES = list(ID_PREFIX)

PROMPT = """לפניך סעיפים ממוספרים מתוך הקובץ {file_name}, שמתעד פרויקט תוכנה.
חלץ מהם פריטים. הסוגים האפשריים:
- decisions: החלטה טכנית שהתקבלה, עם הנימוק אם הוא כתוב
- rules: כלל או הנחיה איך לכתוב קוד, לעצב או לעבוד
- warnings: אזור רגיש, מגבלה או דבר שאסור לשנות בלי בדיקה
- changes: שינוי שכבר בוצע בפרויקט
- tasks: משימה פתוחה שעוד לא בוצעה

בקובץ הזה מותרים רק הסוגים: {allowed_types}

הנחיות:
- כל סעיף ממוספר הוא פריט אחד. אל תמזג סעיפים ואל תדלג עליהם.
- סעיף שהוא רק הקדמה או הסבר כללי על הקובץ הוא לא פריט.
- רק מה שכתוב במפורש. אל תסיק ואל תשלים מידע.
- כתוב בעברית, ושמות של קוד וקבצים כמו במקור.

הסעיפים:
{sections}
"""


class ExtractedItem(BaseModel):
    section: int = Field(description="מספר הסעיף שממנו נלקח הפריט")
    type: ItemType
    title: str = Field(description="כותרת קצרה")
    summary: str = Field(description="משפט או שניים, כולל ערכים מדויקים ונימוק אם יש")
    tags: list[str] = Field(description="1 עד 4 תגיות נושא באנגלית, כמו ui, rtl, db")
    level: Level | None = Field(
        default=None, description="חומרה או עדיפות, רק אם היא כתובה"
    )


class ExtractedItems(BaseModel):
    items: list[ExtractedItem]


class Section(BaseModel):
    number: int
    title: str
    is_intro: bool
    observed_at: date | None
    text: str
    start: int
    end: int


def split_sections(text: str, list_items: bool) -> list[Section]:
    lines = text.splitlines()
    starts, in_code = [], False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code and re.match(r"#{1,6} ", line):
            starts.append(index)
    if not starts or starts[0] != 0:
        starts.insert(0, 0)

    sections = []
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        while end > start and not lines[end - 1].strip():
            end -= 1
        if end - start < 2:
            continue
        bullets = [
            i
            for i in range(start, end)
            if lines[i].startswith("- [" if not list_items else "- ")
        ]
        title = lines[start].lstrip("# ").strip()
        ranges = list(zip(bullets, bullets[1:] + [end])) or [(start, end)]
        for first, last in ranges:
            body = "\n".join(lines[first:last]).strip()
            sections.append(
                Section(
                    number=len(sections) + 1,
                    title=title,
                    is_intro=lines[start].startswith("# "),
                    observed_at=find_date("\n".join(lines[start:end])),
                    text=f"{title}\n{body}" if bullets else body,
                    start=first + 1,
                    end=first + len(body.splitlines()),
                )
            )
    return sections


def make_batches(sections: list[Section]) -> list[list[Section]]:
    batches, size = [[]], 0
    for section in sections:
        if batches[-1] and size + len(section.text) > BATCH_CHARS:
            batches.append([])
            size = 0
        batches[-1].append(section)
        size += len(section.text)
    return [batch for batch in batches if batch]


def find_date(text: str) -> date | None:
    match = DATE_PATTERN.search(text)
    try:
        return date(*map(int, match.groups())) if match else None
    except ValueError:
        return None


def extract_batch(program, file_name, allowed_types, batch) -> list[ExtractedItem]:
    sections = "\n\n".join(f"[סעיף {s.number}]\n{s.text}" for s in batch)
    numbers = {s.number for s in batch}
    for attempt in range(1, ATTEMPTS + 1):
        try:
            found = program(
                file_name=file_name,
                allowed_types=", ".join(allowed_types),
                sections=sections,
            ).items
        except ValueError as error:
            if attempt == ATTEMPTS:
                raise
            print(f"  פלט לא תקין, מנסים שוב ({type(error).__name__})")
        else:
            return [
                i for i in found if i.section in numbers and i.type in allowed_types
            ]


def extract_file(program, tool, path, text) -> list[dict]:
    allowed_types = TYPES_BY_FILE.get(path.name, ALL_TYPES)
    if not allowed_types:
        return []
    sections = split_sections(text, list_items=allowed_types == ["rules"])
    found = []
    for batch in make_batches(sections):
        found += extract_batch(program, path.name, allowed_types, batch)

    def find_missing():
        done = {item.section for item in found}
        return [s for s in sections if s.number not in done and not s.is_intro]

    for batch in make_batches(find_missing()):
        found += extract_batch(program, path.name, allowed_types, batch)
    for section in find_missing():
        print(f"  לא חולץ פריט משורה {section.start}: {section.title}")

    by_number = {s.number: s for s in sections}
    modified = datetime.fromtimestamp(path.stat().st_mtime).date()
    file_date = find_date("\n".join(text.splitlines()[:5])) or modified
    result = []
    for item in sorted(found, key=lambda i: i.section):
        section = by_number[item.section]
        result.append(
            {
                **item.model_dump(exclude={"section"}),
                "observed_at": (section.observed_at or file_date).isoformat(),
                "source": Source(
                    tool=tool,
                    file=path.relative_to(config.PROJECT_DIR).as_posix(),
                    anchor=section.title,
                    line_range=(section.start, section.end),
                ).model_dump(),
            }
        )
    return result


def load_previous() -> tuple[dict, dict]:
    if not ITEMS_FILE.is_file():
        return {}, {}
    data = json.loads(ITEMS_FILE.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        return {}, {}
    hashes = {f["path"]: f["hash"] for s in data["sources"] for f in s["files"]}
    items = {}
    for group in data["items"].values():
        for item in group:
            items.setdefault(item["source"]["file"], []).append(item)
    return hashes, items


def extract_all():
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=ExtractedItems,
        prompt_template_str=PROMPT,
        llm=config.get_llm(temperature=0),
    )
    old_hashes, old_items = load_previous()
    sources, all_items = [], []

    for tool, folders in config.SOURCES.items():
        files = []
        for folder in folders:
            root = config.PROJECT_DIR / folder
            for path in sorted(root.rglob("*")):
                if path.suffix not in (".md", ".mdc"):
                    continue
                text = path.read_text(encoding="utf-8")
                relative = path.relative_to(config.PROJECT_DIR).as_posix()
                file_hash = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
                if old_hashes.get(relative) == file_hash:
                    found, note = old_items.get(relative, []), " (ללא שינוי)"
                else:
                    found, note = extract_file(program, tool, path, text), ""
                print(f"{relative}: {len(found)} פריטים{note}")
                all_items += found
                modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
                files.append(
                    {
                        "path": relative,
                        "last_modified": modified.isoformat(timespec="seconds"),
                        "hash": file_hash,
                    }
                )
        if files:
            sources.append({"tool": tool, "files": files})

    save(sources, all_items)


def save(sources, all_items):
    groups = {item_type: [] for item_type in ID_PREFIX}
    for item in all_items:
        group = groups[item["type"]]
        item["id"] = f"{ID_PREFIX[item['type']]}-{len(group) + 1:03d}"
        group.append(Item(**item).model_dump(mode="json"))

    data = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sources": sources,
        "items": groups,
    }
    ITEMS_FILE.parent.mkdir(exist_ok=True)
    ITEMS_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    counts = ", ".join(f"{name}: {len(group)}" for name, group in groups.items())
    print(f"הסתיים: הפריטים נשמרו ב-data/items.json ({counts})")


if __name__ == "__main__":
    extract_all()
