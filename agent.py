"""ממשק הצ'אט ב-Gradio. הלוגיקה עצמה נמצאת ב-workflow.py."""
import gradio as gr

from workflow import build_workflow


def build_answer_function():
    workflow = build_workflow()

    async def answer(question, history=None):
        try:
            return str(await workflow.run(question=question))
        except Exception as error:  # תקלת רשת, מפתח שגוי או מכסה שנגמרה
            print(f"שגיאה: {type(error).__name__}: {error}")
            return "משהו השתבש בדרך לתשובה. הפרטים מופיעים בטרמינל, ואפשר לנסות שוב."

    return answer


def main():
    gr.ChatInterface(
        fn=build_answer_function(),
        chatbot=gr.Chatbot(rtl=True),
        textbox=gr.Textbox(rtl=True, placeholder="מה תרצי לדעת על הפרויקט?"),
        title="תשאול תיעוד הפרויקט",
        examples=[
            "איך מתקינים את המערכת?",
            "מה הצבע העיקרי של הממשק?",
            "איזה DB נבחר ולמה?",
            "תן לי רשימה של כל ההחלטות הטכניות",
            "מה ההנחיה העדכנית לגבי RTL בממשק?",
            "אילו דברים סומנו כרגישים בשבוע האחרון?",
        ],
        cache_examples=False,
    ).launch(inbrowser=True)


if __name__ == "__main__":
    main()
