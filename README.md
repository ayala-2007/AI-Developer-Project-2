# md-rag

צ'אט שעונה על שאלות מתוך קבצי ה-md שכלי Agentic Coding כותבים. הפרויקט שמתושאל הוא פסנתר המקלדת, עם תיעוד של Claude Code ושל Grok (ויש תמיכה גם ב-Cursor).

## הרצה

צריך [uv](https://docs.astral.sh/uv/) ומפתח של [Cohere](https://dashboard.cohere.com). מפתח של Pinecone הוא אופציונלי.

1. להעתיק את `.env.example` לקובץ בשם `.env` ולמלא מפתח של Cohere.
2. `PROJECT_DIR` מצביע כברירת מחדל ל-`sample-project`, התיעוד לדוגמה שמגיע עם הריפו. אפשר להחליף לנתיב של פרויקט אחר.
3. להתקין: `uv sync`
4. לאנדקס: `uv run prepare.py`
5. להפעיל את הצ'אט: `uv run agent.py` ולפתוח את הכתובת שמודפסת.

ב-Windows אפשר במקום זה ללחוץ פעמיים על `run.bat`, שמבצע את שלבים 3 עד 5.

אחרי כל שינוי בקבצי התיעוד מריצים שוב את `prepare.py`.

## איפה נשמרים הווקטורים

ברירת המחדל היא `VECTOR_STORE=local`: שמירה בתיקייה `storage` במחשב. כדי לעבור ל-Pinecone ממלאים ב-`.env` את `PINECONE_API_KEY`, משנים ל-`VECTOR_STORE=pinecone` ומריצים שוב את `prepare.py`.

## דוגמאות לשאלות

חיפוש לפי משמעות:

- איך מתקינים את המערכת?
- מה הצבע העיקרי של הממשק?
- איזה DB נבחר ולמה?
- למה אין צליל כשפותחים את הדף?

שליפה מטבלת הפריטים:

- תן לי רשימה של כל ההחלטות הטכניות
- מה ההנחיה העדכנית לגבי RTL בממשק?
- אילו דברים סומנו כרגישים בשבוע האחרון?
- אילו אזהרות חמורות יש?
- אילו משימות פתוחות יש ב-Claude?

## איך זה עובד

הקוד בנוי כ-Workflow של LlamaIndex: כל Step מקבל Event, ומחזיר Event שקובע מה הצעד הבא.
Router בוחר לכל שאלה אחד משני מסלולים: חיפוש סמנטי ב-Pinecone, או שליפה מטבלת פריטים שחולצה מראש מהתיעוד.

```mermaid
flowchart TD
    Q([שאלה]) -->|StartEvent| V[validate_question]
    V -->|"StopEvent: קלט לא תקין"| X([הודעה למשתמשת])
    V -->|QuestionReadyEvent| T[route - LLM]
    T -->|SearchEvent| R[retrieve]
    R -->|ResultsEvent| C[check_results]
    C -->|"WeakResultsEvent: ציון נמוך, פעם אחת"| W[rewrite - LLM]
    W -->|SearchEvent| R
    C -->|"StopEvent: אין תוצאות"| X
    C -->|ContextReadyEvent| S[synthesize - LLM]
    T -->|StructuredEvent| B[build_query - LLM]
    B -->|ItemsQueryEvent| I[run_items_query]
    I -->|"SearchEvent: אין פריטים"| R
    I -->|ItemsReadyEvent| M[synthesize_items - LLM]
    S -->|DraftAnswerEvent| A[check_answer]
    M -->|DraftAnswerEvent| A
    A -->|StopEvent| Z([תשובה ומקורות])
```

תרשים מפורט יותר נמצא בקובץ `workflow-diagram.html`.

### הנתונים המובנים

`prepare.py` מחלץ מהתיעוד חמישה סוגי פריטים ל-`data/items.json`: החלטות, כללים, אזהרות, שינויים ומשימות. לכל פריט יש כותרת, תקציר, תגיות, תאריך, והמקור המדויק (כלי, קובץ, כותרת ושורות). קובץ שלא השתנה לא נשלח שוב ל-LLM. אחרי שינוי בפרומפט או בסכמה מוחקים את `data/items.json` ומריצים שוב.

## בדיקות

`uv run python -m unittest` בודק את כל המסלולים עם רכיבים מדומים, בלי מפתחות ובלי רשת.

## מבנה

- `config.py` – הגדרות, חיבור ל-Cohere, ושמירה מקומית או ב-Pinecone
- `prepare.py` – טעינה, חיתוך, embedding ושמירה
- `extract.py` – חילוץ הפריטים המובנים
- `items.py` – הסכמה והסינון של הפריטים
- `workflow.py` – הצעדים, האירועים והניתוב
- `agent.py` – ממשק הצ'אט
- `test_workflow.py` – בדיקות
- `workflow-diagram.html` – תרשים זרימה
- `sample-project/` – קבצי התיעוד לדוגמה של Claude Code ושל Grok
