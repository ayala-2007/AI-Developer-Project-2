"""בודק את כל המסלולים ב-Workflow עם רכיבים מדומים, בלי רשת ובלי מפתחות.

הרצה: uv run python -m unittest
"""
import unittest
from datetime import date
from types import SimpleNamespace

from llama_index.core.llms import ChatMessage, ChatResponse
from llama_index.core.schema import NodeWithScore, TextNode

import workflow as wf
from extract import split_sections
from items import Item, ItemQuery, Source, drop_invented_dates, run_query


def make_node(node_id, score):
    metadata = {"file_path": f"{node_id}.md", "title": node_id}
    return NodeWithScore(
        node=TextNode(id_=node_id, text="תוכן", metadata=metadata), score=score
    )


def make_item(item_id, item_type="decisions", title="כותרת", day=20, level=None):
    source = Source(tool="grok", file="a.md", anchor="סעיף", line_range=(1, 2))
    return Item(
        id=item_id,
        type=item_type,
        title=title,
        summary="תקציר",
        level=level,
        observed_at=date(2026, 12, day),
        source=source,
    )


class FakeSelector:
    """בוחר תמיד באותו מסלול."""

    def __init__(self, index):
        self.index = index

    def select(self, choices, question):
        return SimpleNamespace(selections=[SimpleNamespace(index=self.index)])


class FakeRetriever:
    """מחזיר רשימת תוצאות אחרת בכל חיפוש."""

    def __init__(self, *results):
        self.results = list(results)
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return self.results[len(self.queries) - 1]


class FakeLLM:
    def __init__(self, text="ניסוח חדש"):
        self.text = text

    def chat(self, messages):
        return ChatResponse(message=ChatMessage(role="assistant", content=self.text))


class FakeSynthesizer:
    def __init__(self, text="תשובה"):
        self.text = text
        self.calls = []

    def synthesize(self, question, nodes):
        self.calls.append((question, [n.node_id for n in nodes]))
        return self.text


class WorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def ask(self, question, *results, answer="תשובה", rewrite="ניסוח חדש"):
        self.retriever = FakeRetriever(*results)
        self.synthesizer = FakeSynthesizer(answer)
        flow = wf.RagWorkflow(
            self.retriever,
            FakeLLM(rewrite),
            self.synthesizer,
            items=[],
            selector=None,
            query_program=None,
        )
        return str(await flow.run(question=question))

    async def ask_items(self, items, query, answer, route=wf.STRUCTURED_ROUTE):
        """שאלה כשיש טבלה. query הוא מה שה-LLM כביכול בנה, או שגיאה."""

        def query_program(**kwargs):
            if isinstance(query, Exception):
                raise query
            return query

        self.retriever = FakeRetriever([make_node("a", 0.6)])
        flow = wf.RagWorkflow(
            self.retriever,
            FakeLLM(answer),
            FakeSynthesizer("תשובה מהחיפוש"),
            items=items,
            selector=FakeSelector(route),
            query_program=query_program,
        )
        return str(await flow.run(question="שאלה"))

    async def test_bad_input_stops_before_search(self):
        cases = {
            "": wf.MSG_EMPTY,
            "   ": wf.MSG_EMPTY,
            None: wf.MSG_EMPTY,
            "??? 123": wf.MSG_NOT_A_QUESTION,
            "א" * 501: wf.MSG_TOO_LONG,
        }
        for question, expected in cases.items():
            self.assertEqual(await self.ask(question), expected)
            self.assertEqual(self.retriever.queries, [])

    async def test_good_results_answer_after_one_search(self):
        result = await self.ask("שאלה", [make_node("a", 0.6), make_node("b", 0.1)])
        self.assertEqual(self.retriever.queries, ["שאלה"])
        self.assertEqual(self.synthesizer.calls, [("שאלה", ["a"])])  # b סונן
        self.assertIn("a.md", result)
        self.assertNotIn(wf.NOTE_LOW_CONFIDENCE, result)

    async def test_weak_results_search_again_and_merge(self):
        result = await self.ask(
            "שאלה",
            [make_node("a", 0.35), make_node("b", 0.32)],
            [make_node("c", 0.7), make_node("a", 0.5)],
        )
        self.assertEqual(self.retriever.queries, ["שאלה", "ניסוח חדש"])
        # התשובה היא לשאלה המקורית, והקטע a מופיע פעם אחת
        self.assertEqual(self.synthesizer.calls, [("שאלה", ["c", "a", "b"])])
        self.assertNotIn(wf.NOTE_LOW_CONFIDENCE, result)

    async def test_still_weak_answers_with_warning(self):
        result = await self.ask("שאלה", [make_node("a", 0.35)], [make_node("a", 0.36)])
        self.assertEqual(len(self.retriever.queries), 2)
        self.assertIn(wf.NOTE_LOW_CONFIDENCE, result)

    async def test_no_results_stops_without_answering(self):
        result = await self.ask("שאלה", [], [make_node("a", 0.1)])
        self.assertEqual(result, wf.MSG_NOT_FOUND)
        self.assertEqual(len(self.retriever.queries), 2)
        self.assertEqual(self.synthesizer.calls, [])

    async def test_empty_rewrite_falls_back_to_question(self):
        await self.ask("שאלה", [], [], rewrite="  ")
        self.assertEqual(self.retriever.queries, ["שאלה", "שאלה"])

    async def test_empty_answer_is_caught(self):
        for answer in ("", "Empty Response"):
            result = await self.ask("שאלה", [make_node("a", 0.6)], answer=answer)
            self.assertEqual(result, wf.MSG_NO_ANSWER)

    async def test_router_can_choose_search(self):
        result = await self.ask_items([make_item("dec-001")], ItemQuery(), "x", route=0)
        self.assertIn("תשובה מהחיפוש", result)

    async def test_items_route_skips_vector_search(self):
        items = [make_item("dec-001"), make_item("warn-001", "warnings")]
        query = ItemQuery(types=["decisions"])
        result = await self.ask_items(items, query, "החלטה [dec-001]")
        self.assertEqual(self.retriever.queries, [])
        self.assertIn("1 פריטים", result)
        self.assertNotIn("נוספים", result)

    async def test_items_skipped_by_llm_are_added(self):
        items = [make_item("dec-001"), make_item("dec-002", title="נשכחה")]
        result = await self.ask_items(items, ItemQuery(), "רק [dec-001]")
        self.assertIn("נשכחה [dec-002]", result)

    async def test_latest_question_does_not_list_everything(self):
        items = [make_item("dec-001"), make_item("dec-002")]
        result = await self.ask_items(items, ItemQuery(wants_all=False), "[dec-001]")
        self.assertNotIn("dec-002", result)

    async def test_no_items_or_bad_query_falls_back_to_search(self):
        for query in (ItemQuery(keywords=["אין כזה"]), ValueError("JSON שבור")):
            result = await self.ask_items([make_item("dec-001")], query, "x")
            self.assertIn("תשובה מהחיפוש", result)


class ItemsTest(unittest.TestCase):
    def test_query_filters_and_sorts(self):
        items = [
            make_item("warn-001", "warnings", "RTL במסך", day=9, level="high"),
            make_item("warn-002", "warnings", "צבע", day=20, level="low"),
            make_item("rule-001", "rules", "כלל rtl", day=15),
        ]

        def ids(**query):
            return [item.id for item in run_query(items, ItemQuery(**query))]

        self.assertEqual(ids(), ["warn-002", "rule-001", "warn-001"])  # מהחדש לישן
        self.assertEqual(ids(types=["warnings"], level="high"), ["warn-001"])
        self.assertEqual(ids(keywords=["Rtl"]), ["rule-001", "warn-001"])
        self.assertEqual(ids(date_from="2026-12-15"), ["warn-002", "rule-001"])
        self.assertEqual(ids(date_to="2026-12-14"), ["warn-001"])
        self.assertEqual(ids(tool="cursor"), [])

    def test_dates_are_kept_only_for_time_questions(self):
        query = ItemQuery(types=["decisions"], date_from="2026-12-13")
        kept = drop_invented_dates(query, "מה הוחלט בשבוע האחרון?")
        self.assertEqual(kept, query)
        dropped = drop_invented_dates(query, "תן לי את כל ההחלטות")
        self.assertIsNone(dropped.date_from)
        self.assertEqual(dropped.types, ["decisions"])

    def test_sections_keep_line_numbers(self):
        text = "# קובץ\nהקדמה\n\n## כללים 2026-12-09\n\n- אחד\n- שניים\n  המשך\n"
        rules = [s for s in split_sections(text, list_items=True) if not s.is_intro]
        self.assertEqual([(s.start, s.end) for s in rules], [(6, 6), (7, 8)])
        self.assertEqual(rules[0].observed_at, date(2026, 12, 9))
        whole = [s for s in split_sections(text, list_items=False) if not s.is_intro]
        self.assertEqual([(s.start, s.end) for s in whole], [(4, 8)])


if __name__ == "__main__":
    unittest.main()
