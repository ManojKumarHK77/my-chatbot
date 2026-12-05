import os
import streamlit as st
from google import genai
from google.genai import types, errors

# ================== CONFIG (edit these) ==================
PROJECT_TITLE = "Ask Me Anything - AI Chatbot"
COLLEGE_INFO = "College Project by Manoj Kumar H K, CSE dept, SSCE"
MODEL = "gemini-3.1-flash-lite"     # if you get a "model not found" error, see the note in the chat
MAX_MESSAGES_PER_VISITOR = 15      # free plan has daily limits, so keep this small
SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable AI assistant that answers questions on any "
    "topic: studies, science, math, coding, history, career advice, current events "
    "and everyday life. Give clear, accurate, well-organized answers. Explain "
    "step by step when it helps. Reply in the same language the user writes in. "
    "If you are not sure about something, say so honestly. For medical, legal or "
    "financial questions, give helpful general information and suggest consulting "
    "a professional for personal decisions."
)
EXAMPLES = [
    "Explain machine learning in simple words",
    "Help me write a Python program to sort a list",
    "What are the latest technology news today?",
    "Give me tips to prepare for placements",
]
# =========================================================

st.set_page_config(page_title=PROJECT_TITLE, page_icon="🤖", layout="centered")

# ---- API key: from Streamlit secrets or environment variable (never shown to users)
api_key = None
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.getenv("GEMINI_API_KEY")

st.title("🤖 " + PROJECT_TITLE)
st.caption("Ask me anything - studies, coding, science, career, current events and more.")

if not api_key:
    st.error("The app owner has not set up the API key yet.")
    st.stop()

client = genai.Client(api_key=api_key)

# ---- Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "count" not in st.session_state:
    st.session_state.count = 0
if "pending" not in st.session_state:
    st.session_state.pending = None

# ---- Sidebar
with st.sidebar:
    st.header("About")
    st.markdown(COLLEGE_INFO)
    st.markdown(
        "This chatbot is powered by **Google Gemini** and can search the web "
        "for current information."
    )
    st.info("AI can make mistakes. Please verify important information.")
    if st.button("🗑️ New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---- Show history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ---- Example questions (only when chat is empty)
if not st.session_state.messages:
    st.write("**Try asking:**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = q
            st.rerun()


def build_contents():
    contents = []
    for m in st.session_state.messages[-20:]:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    return contents


def stream_reply():
    contents = build_contents()
    with_search = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[types.Tool(google_search=types.GoogleSearch())],
    )
    plain = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    try:
        for chunk in client.models.generate_content_stream(
            model=MODEL, contents=contents, config=plain
        ):
            if chunk.text:
                yield chunk.text
    except errors.APIError as e:
        if getattr(e, "code", None) == 429:
            raise
        # web search not available -> answer without it
        for chunk in client.models.generate_content_stream(
            model=MODEL, contents=contents, config=plain
        ):
            if chunk.text:
                yield chunk.text


# ---- Input
prompt = st.chat_input("Type your question here...")
if st.session_state.pending:
    prompt = st.session_state.pending
    st.session_state.pending = None

if prompt:
    if st.session_state.count >= MAX_MESSAGES_PER_VISITOR:
        st.warning("You have reached the message limit for this session. Thank you for trying the chatbot!")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.count += 1
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply())
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except errors.APIError as e:
            st.session_state.messages.pop()
            if getattr(e, "code", None) == 429:
                st.error(f"Real error: {e}")
            else:
                st.error("Something went wrong. Please try again.")
        except Exception:
            st.session_state.messages.pop()
            st.error("Something went wrong. Please try again.")
