"""ה-Workflow: מה קורה מרגע שנשאלה שאלה ועד שיש תשובה (שלבים ב' ו-ג').

איך קוראים את הקובץ הזה
------------------------
* Step  = פונקציה עם @step מעליה. היא עושה דבר אחד.
* Event = הודעה קטנה שעוברת בין צעדים. למשל SearchEvent אומר "יש מה לחפש".
* State = זיכרון משותף לכל הריצה (ctx.store).

אף צעד לא קורא לצעד אחר בשמו! LlamaIndex מסתכל על הטיפוסים:
    async def retrieve(self, ctx, ev: SearchEvent) -> ResultsEvent
פירושו: "כשמישהו שולח SearchEvent, תריץ אותי. בסוף אני אשלח ResultsEvent".
כך LlamaIndex יודע לחבר את הצעדים לבד.

המסלולים:
    validate_question -> route --(חיפוש)--> retrieve -> check_results -> synthesize ------+
                           |                   ^             |                            |
                           |                   +- rewrite <--+ (תוצאות חלשות, פעם אחת)     v
                           |                                                        check_answer
                           +--(טבלה)--> build_query -> run_items_query -> synthesize_items -^
"""
import asyncio
from datetime import date

from llama_index.core import (
    PromptTemplate,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
    load_index_from_storage,
)
from llama_index.core.llms import ChatMessage
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.schema import NodeWithScore
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import ToolMetadata
from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

import config
from items import Item, ItemQuery, drop_invented_dates, load_items, run_query

# ---------- הגדרות שאפשר לשחק איתן ----------

TOP_K = 6  # כמה קטעים להביא בכל חיפוש
MIN_SCORE = 0.3  # קטע עם ציון נמוך מזה נזרק
# אם גם הציון הכי גבוה נמוך מזה, מחפשים שוב בניסוח אחר.
# איך נבחר 0.45: שאלות על הפרויקט קיבלו 0.49 ומעלה, ושאלות לא קשורות 0.43 ומטה.
GOOD_SCORE = 0.45
MAX_SEARCHES = 2  # חיפוש ראשון + ניסיון נוסף אחד. בלי הגבלה הייתה נוצרת לולאה
MAX_QUESTION_LENGTH = 500

# ---------- הפרומפטים ----------

# context_str ו-query_str הם שמות קבועים ש-LlamaIndex ממלא: הקטעים והשאלה
ANSWER_PROMPT = PromptTemplate(
    "לפניך קטעים מתיעוד של פרויקט תוכנה, שנכתבו בידי כלי קידוד שונים.\n"
    "---------------------\n{context_str}\n---------------------\n"
    "ענה בעברית על השאלה, רק לפי הקטעים. "
    "אם התשובה לא מופיעה בהם, אמור שהמידע לא נמצא בתיעוד. "
    "אם יש סתירה בין הקטעים, ציין אותה ואת התאריך של כל אחד.\n"
    "שאלה: {query_str}\nתשובה: "
)

REWRITE_PROMPT = (
    "השאלה הבאה נשאלה על תיעוד של פרויקט תוכנה, והחיפוש לא מצא תוצאות טובות.\n"
    "נסח אותה מחדש בעברית, במילים אחרות ועם מונחים טכניים שסביר שיופיעו בתיעוד. "
    "אל תוסיף נושא שלא מופיע בשאלה. החזר רק את הניסוח החדש.\n"
    "שאלה: {question}"
)

QUERY_PROMPT = """המר את השאלה לשאילתה על טבלת פריטים שחולצו מתיעוד של פרויקט תוכנה.
סוגי הפריטים:
- decisions: החלטות טכניות
- rules: כללים והנחיות
- warnings: אזהרות, רגישויות, מגבלות ו"לא לגעת"
- changes: שינויים שבוצעו
- tasks: משימות פתוחות

הנחיות:
- מלא רק תנאים שהשאלה מבקשת במפורש. תנאי מיותר מסתיר תשובות.
- date_from ו-date_to רק אם יש בשאלה ביטוי של זמן. אחרת השאר אותם ריקים.
  התאריך היום הוא {today}, ו"בשבוע האחרון" הוא date_from של לפני 7 ימים.
- tool אם השאלה מזכירה את Claude, Cursor או Grok ככלי. במקרה כזה השם שלו לא נכנס ל-keywords.
- keywords רק אם יש נושא מסוים, למשל RTL או צבע. כתוב כל מילה גם בעברית וגם באנגלית, בצורת היחיד.
- מילים כמו "רגיש", "החלטה", "טכני" או "כל" הן לא נושא, כי הסוג כבר מבטא אותן.
- wants_all הוא false רק כשמבקשים את ההנחיה העדכנית או מה בתוקף עכשיו.

שאלה: {question}
"""

ITEMS_PROMPT = (
    "לפניך כל הפריטים שנמצאו בטבלה עבור השאלה, מהחדש לישן.\n"
    "{items}\n\n"
    "ענה בעברית על השאלה, רק לפי הפריטים. {style}\n"
    "ליד כל פריט שהזכרת כתוב את המזהה שלו בסוגריים מרובעים, בדיוק כמו שהוא מופיע.\n"
    "אם פריטים סותרים זה את זה, ציין את הסתירה, את הכלי ואת התאריך של כל אחד. "
    "אם אין סתירה, אל תזכיר את זה.\n"
    "שאלה: {question}"
)
STYLE_ALL = "כתוב רשימה עם כל הפריטים, שורה קצרה לכל אחד, ואל תדלג על אף אחד."
STYLE_LATEST = "ענה לפי הפריטים העדכניים ביותר שנוגעים לשאלה, וציין את התאריך."

# ה-Router קורא את התיאורים האלה כדי לבחור מסלול, לכן הניסוח שלהם חשוב.
# הסדר קובע: 0 = חיפוש לפי משמעות, 1 = שליפה מהטבלה
ROUTES = [
    ToolMetadata(
        name="semantic_search",
        description=(
            "שאלה נקודתית או הסבר: איך משהו עובד, למה נבחר, מה הערך של משהו, "
            "איך מתקינים. גם כל שאלה כללית או שאלה שלא ברור לאן היא שייכת."
        ),
    ),
    ToolMetadata(
        name="structured_items",
        description=(
            "שאלה שצריך בשבילה כיסוי מלא, תאריך או עדכניות: רשימה של כל ההחלטות, "
            "הכללים, האזהרות, השינויים או המשימות; מה ההנחיה העדכנית בנושא; "
            "מה סומן או השתנה בתקופה מסוימת; פריטים לפי רמת חומרה."
        ),
    ),
]
STRUCTURED_ROUTE = 1

# ---------- הודעות למשתמשת ----------

MSG_EMPTY = "צריך לכתוב שאלה."
MSG_NOT_A_QUESTION = "לא הצלחתי להבין את השאלה. אפשר לנסח אותה במילים?"
MSG_TOO_LONG = f"השאלה ארוכה מדי. אפשר לקצר אותה עד {MAX_QUESTION_LENGTH} תווים?"
MSG_NOT_FOUND = "לא נמצא בתיעוד מידע שקשור לשאלה."
MSG_NO_ANSWER = "נמצא מידע מתאים, אבל לא התקבלה תשובה. אפשר לנסות שוב."
NOTE_LOW_CONFIDENCE = "⚠️ ההתאמה בין השאלה לתיעוד חלשה, ולכן כדאי לבדוק את המקורות."


# ---------- Events ----------
# כל Event הוא מחלקה קטנה עם השדות שהצעד הבא צריך, ולא יותר.
# מה שנדרש לאורך כל הדרך (כמו השאלה המקורית) נשמר ב-State ולא עובר מיד ליד.


class QuestionReadyEvent(Event):
    """השאלה תקינה, אפשר לבחור מסלול."""


class SearchEvent(Event):
    """יש ניסוח שאפשר לחפש."""

    query: str


class ResultsEvent(Event):
    """החיפוש הסתיים."""

    nodes: list[NodeWithScore]


class WeakResultsEvent(Event):
    """התוצאות חלשות מדי, צריך ניסוח אחר."""


class ContextReadyEvent(Event):
    """יש מספיק הקשר כדי לנסח תשובה."""

    nodes: list[NodeWithScore]
    low_confidence: bool


class StructuredEvent(Event):
    """השאלה מתאימה לטבלת הפריטים."""


class ItemsQueryEvent(Event):
    """ה-LLM תרגם את השאלה לשאילתה."""

    query: ItemQuery


class ItemsReadyEvent(Event):
    """נמצאו פריטים בטבלה."""

    items: list[Item]
    wants_all: bool


class DraftAnswerEvent(Event):
    """ה-LLM החזיר תשובה, ועוד לא בדקנו אותה. שני המסלולים נפגשים כאן."""

    text: str
    sources: list[str]
    low_confidence: bool = False
    must_mention: list[Item] = []  # פריטים שאסור שיחסרו בתשובה


# ---------- Workflow ----------


class RagWorkflow(Workflow):
    """הרכיבים מגיעים מבחוץ, ולכן בבדיקות אפשר להחליף אותם במדומים."""

    def __init__(
        self, retriever, llm, synthesizer, items, selector, query_program, **kwargs
    ):
        super().__init__(**kwargs)
        self.retriever = retriever  # מחפש ב-Pinecone
        self.llm = llm  # Cohere
        self.synthesizer = synthesizer  # מנסח תשובה מתוך קטעים
        self.items = items  # הטבלה מ-data/items.json
        self.selector = selector  # ה-Router
        self.query_program = query_program  # שאלה -> ItemQuery
        self.score_filter = SimilarityPostprocessor(similarity_cutoff=MIN_SCORE)

    # ----- התחלה משותפת -----

    @step
    async def validate_question(
        self, ctx: Context, ev: StartEvent
    ) -> QuestionReadyEvent | StopEvent:
        """בודק שהקלט הוא שאלה, לפני שמשלמים על חיפוש ועל LLM.

        הסימן | אומר "או": הצעד מחזיר אחד מהשניים, וזה מה שקובע לאן ממשיכים.
        StopEvent עוצר את כל ה-Workflow, ומה שב-result הוא התשובה.
        """
        question = (ev.get("question") or "").strip()
        if not question:
            return StopEvent(result=MSG_EMPTY)
        # isalpha מזהה אותיות בכל שפה. "???" או "123" הם לא שאלה
        if sum(char.isalpha() for char in question) < 2:
            return StopEvent(result=MSG_NOT_A_QUESTION)
        if len(question) > MAX_QUESTION_LENGTH:
            return StopEvent(result=MSG_TOO_LONG)

        # שומרים ב-State את מה שצעדים אחרים יצטרכו בהמשך
        await ctx.store.set("question", question)
        await ctx.store.set("searches", 0)  # כמה פעמים כבר חיפשנו
        await ctx.store.set("found", {})  # כל הקטעים שנמצאו עד עכשיו
        return QuestionReadyEvent()

    @step
    async def route(
        self, ctx: Context, ev: QuestionReadyEvent
    ) -> SearchEvent | StructuredEvent:
        """Router: ה-LLM קורא את השאלה ואת התיאורים ב-ROUTES, ובוחר מסלול."""
        question = await ctx.store.get("question")
        if not self.items:  # עוד לא חולצו נתונים, אז נשאר רק חיפוש
            return SearchEvent(query=question)
        try:
            # הקריאה ל-Cohere חוסמת עד שיש תשובה. to_thread מריץ אותה ב-thread נפרד,
            # כדי שהצ'אט לא יקפא בינתיים. await אומר "תחכה כאן לתוצאה".
            result = await asyncio.to_thread(self.selector.select, ROUTES, question)
            structured = result.selections[0].index == STRUCTURED_ROUTE
        except ValueError:  # ה-LLM ענה בפורמט לא צפוי. חיפוש הוא ברירת מחדל בטוחה
            structured = False
        print(f"\nשאלה: {question}\nמסלול: {'טבלה' if structured else 'חיפוש'}")
        return StructuredEvent() if structured else SearchEvent(query=question)

    # ----- מסלול 1: חיפוש לפי משמעות -----

    @step
    async def retrieve(self, ctx: Context, ev: SearchEvent) -> ResultsEvent:
        """חיפוש וקטורי: הופך את השאלה למספרים, ומביא את הקטעים הקרובים אליה."""
        new_nodes = await asyncio.to_thread(self.retriever.retrieve, ev.query)

        # בחיפוש חוזר מצרפים לתוצאות הקודמות. אם קטע נמצא פעמיים,
        # נשאר רק העותק עם הציון הגבוה, ולכן found הוא מילון לפי מזהה.
        searches = await ctx.store.get("searches") + 1
        found = await ctx.store.get("found")
        for node in new_nodes:
            known = found.get(node.node_id)
            if known is None or (node.score or 0) > (known.score or 0):
                found[node.node_id] = node
        await ctx.store.set("searches", searches)
        await ctx.store.set("found", found)

        # ההדפסה לטרמינל עוזרת להבין למה התקבלה תשובה מסוימת
        print(f"חיפוש {searches}: {ev.query}")
        for node in new_nodes:
            print(f"  {node.score or 0:.3f}  {describe_node(node)}")

        best_first = sorted(found.values(), key=lambda n: n.score or 0, reverse=True)
        return ResultsEvent(nodes=best_first[:TOP_K])

    @step
    async def check_results(
        self, ctx: Context, ev: ResultsEvent
    ) -> WeakResultsEvent | ContextReadyEvent | StopEvent:
        """מחליט לפי הציונים מה עושים. אין כאן LLM: תנאי פשוט מהיר וזול יותר."""
        nodes = self.score_filter.postprocess_nodes(ev.nodes)  # זורק ציונים נמוכים
        confident = bool(nodes) and nodes[0].score >= GOOD_SCORE

        if not confident and await ctx.store.get("searches") < MAX_SEARCHES:
            return WeakResultsEvent()  # -> rewrite
        if not nodes:
            return StopEvent(result=MSG_NOT_FOUND)  # סוף
        return ContextReadyEvent(nodes=nodes, low_confidence=not confident)

    @step
    async def rewrite(self, ctx: Context, ev: WeakResultsEvent) -> SearchEvent:
        """מבקש ניסוח אחר. הוא מחזיר SearchEvent, ולכן retrieve ירוץ שוב - זו הלולאה."""
        question = await ctx.store.get("question")
        new_query = await self.ask_llm(REWRITE_PROMPT.format(question=question))
        return SearchEvent(query=new_query or question)

    @step
    async def synthesize(self, ctx: Context, ev: ContextReadyEvent) -> DraftAnswerEvent:
        """ה-LLM מנסח תשובה לשאלה המקורית (מה-State), לא לניסוח החדש."""
        question = await ctx.store.get("question")
        response = await asyncio.to_thread(
            self.synthesizer.synthesize, question, nodes=ev.nodes
        )
        return DraftAnswerEvent(
            text=str(response).strip(),
            # dict.fromkeys מסיר כפילויות ושומר על הסדר
            sources=list(dict.fromkeys(describe_node(node) for node in ev.nodes)),
            low_confidence=ev.low_confidence,
        )

    # ----- מסלול 2: שליפה מטבלת הפריטים -----

    @step
    async def build_query(
        self, ctx: Context, ev: StructuredEvent
    ) -> ItemsQueryEvent | SearchEvent:
        """ה-LLM מתרגם שאלה חופשית לשאילתה עם שדות קבועים (ItemQuery).

        לדוגמה: "אילו אזהרות חמורות יש?" -> types=["warnings"], level="high"
        """
        question = await ctx.store.get("question")
        try:
            query = await asyncio.to_thread(
                self.query_program, question=question, today=date.today().isoformat()
            )
        except ValueError:  # השאילתה לא מתאימה לסכמה, אז עוברים לחיפוש רגיל
            return SearchEvent(query=question)
        query = drop_invented_dates(query, question)
        print(f"שאילתה: {query.model_dump_json(exclude_defaults=True)}")
        return ItemsQueryEvent(query=query)

    @step
    async def run_items_query(
        self, ctx: Context, ev: ItemsQueryEvent
    ) -> ItemsReadyEvent | SearchEvent:
        """מריץ את השאילתה בקוד רגיל. לכן הסינון מדויק ושום פריט לא נשמט."""
        found = run_query(self.items, ev.query)
        print(f"נמצאו {len(found)} פריטים")
        if not found:  # אולי המידע קיים בתיעוד אבל לא בטבלה
            return SearchEvent(query=await ctx.store.get("question"))
        return ItemsReadyEvent(items=found, wants_all=ev.query.wants_all)

    @step
    async def synthesize_items(
        self, ctx: Context, ev: ItemsReadyEvent
    ) -> DraftAnswerEvent:
        """ה-LLM מנסח תשובה מתוך הפריטים שנשלפו."""
        prompt = ITEMS_PROMPT.format(
            items="\n".join(describe_item(item) for item in ev.items),
            style=STYLE_ALL if ev.wants_all else STYLE_LATEST,
            question=await ctx.store.get("question"),
        )
        files = [item.source.file for item in ev.items]
        return DraftAnswerEvent(
            text=await self.ask_llm(prompt),
            sources=[
                f"`{file}` – {files.count(file)} פריטים" for file in dict.fromkeys(files)
            ],
            must_mention=ev.items if ev.wants_all else [],
        )

    # ----- סוף משותף -----

    @step
    async def check_answer(self, ev: DraftAnswerEvent) -> StopEvent:
        """הבדיקה האחרונה לפני שהתשובה מוצגת."""
        # LlamaIndex מחזיר את הטקסט "Empty Response" כשה-LLM לא החזיר כלום
        if not ev.text or ev.text == "Empty Response":
            return StopEvent(result=MSG_NO_ANSWER)
        parts = [ev.text]

        # LLM עלול לדלג על פריטים ברשימה ארוכה. המזהים מאפשרים לקוד לגלות
        # מה חסר ולהשלים, במקום לסמוך על ה-LLM.
        missing = [item for item in ev.must_mention if item.id not in ev.text]
        if missing:
            lines = "\n".join(f"- {item.title} [{item.id}]" for item in missing)
            parts.append(f"**פריטים נוספים מהטבלה:**\n{lines}")

        if ev.low_confidence:
            parts.append(NOTE_LOW_CONFIDENCE)
        parts.append("**מקורות:**\n" + "\n".join(f"- {s}" for s in ev.sources))
        return StopEvent(result="\n\n".join(parts))

    async def ask_llm(self, prompt: str) -> str:
        """פונקציית עזר, לא צעד: אין מעליה @step."""
        message = ChatMessage(role="user", content=prompt)
        response = await asyncio.to_thread(self.llm.chat, [message])
        return (response.message.content or "").strip()


def describe_node(node: NodeWithScore) -> str:
    metadata = node.metadata
    return f"`{metadata.get('file_path', '?')}` – {metadata.get('title', '')}"


def describe_item(item: Item) -> str:
    level = f" | רמה: {item.level}" if item.level else ""
    return (
        f"[{item.id}] {item.title}: {item.summary} | סוג: {item.type}{level}"
        f" | תאריך: {item.observed_at} | כלי: {item.source.tool}"
    )


# ---------- חיבור לשירותים האמיתיים ----------


def load_index():
    """מתחבר לקטעים ש-prepare.py כבר שמר. כאן לא יוצרים embeddings חדשים לתיעוד."""
    # search_query: כך Cohere יודע שהטקסט הוא שאלה ולא מסמך
    embed_model = config.get_embed_model("search_query")
    if config.VECTOR_STORE == "pinecone":
        return VectorStoreIndex.from_vector_store(
            config.get_vector_store(), embed_model=embed_model
        )
    if not config.STORAGE_DIR.is_dir():
        raise SystemExit("עדיין אין נתונים. קודם מריצים: uv run prepare.py")
    storage = StorageContext.from_defaults(persist_dir=str(config.STORAGE_DIR))
    return load_index_from_storage(storage, embed_model=embed_model)


def build_workflow() -> RagWorkflow:
    """מרכיב את ה-Workflow עם Cohere ו-Pinecone האמיתיים."""
    llm = config.get_llm()
    # לבחירת מסלול ולשאילתה רוצים תשובה עקבית ולא יצירתית, לכן temperature=0
    precise_llm = config.get_llm(temperature=0)
    return RagWorkflow(
        retriever=load_index().as_retriever(similarity_top_k=TOP_K),
        llm=llm,
        synthesizer=get_response_synthesizer(
            llm=llm,
            response_mode=ResponseMode.COMPACT,  # דוחס את כל הקטעים לקריאה אחת
            text_qa_template=ANSWER_PROMPT,
        ),
        items=load_items(),
        selector=LLMSingleSelector.from_defaults(llm=precise_llm),
        query_program=LLMTextCompletionProgram.from_defaults(
            output_cls=ItemQuery, prompt_template_str=QUERY_PROMPT, llm=precise_llm
        ),
        timeout=180,  # שניות. רשימה ארוכה לוקחת ל-LLM זמן לכתוב
    )
