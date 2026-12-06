import os
import mimetypes
from datetime import datetime, timezone, timedelta

import streamlit as st
from google import genai
from google.genai import types, errors

# ================== CONFIG (edit these) ==================
PROJECT_TITLE = "Ask Me Anything - AI Chatbot"
COLLEGE_INFO = "College Project by Manoj Kumar H K, CSE Dept, SSCE"
MODEL = "gemini-3.1-flash-lite"
MAX_MESSAGES_PER_VISITOR = 15      # free plan has daily limits, so keep this small
MAX_FILE_MB = 10                   # per file
MAX_FILES_PER_MESSAGE = 4
SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable AI assistant that answers questions on any "
    "topic: studies, science, math, coding, history, career advice, current events "
    "and everyday life. You can also look at photos, read PDFs and text files that "
    "the user shares, and answer questions about them. Give clear, accurate, "
    "well-organized answers. Explain step by step when it helps. Reply in the same "
    "language the user writes in. If you are not sure about something, say so "
    "honestly. For medical, legal or financial questions, give helpful general "
    "information and suggest consulting a professional for personal decisions."
)
EXAMPLES = [
    "Explain machine learning in simple words",
    "Help me write a Python program to sort a list",
    "What are the latest technology news today?",
    "Give me tips to prepare for placements",
]
# =========================================================

IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(page_title=PROJECT_TITLE, page_icon="🤖", layout="centered")

# ---- API key: from Streamlit secrets or environment variable (never shown to users)
api_key = None
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.getenv("GEMINI_API_KEY")

st.title("🤖 " + PROJECT_TITLE)
st.caption("Ask me anything - or upload a photo, PDF or text file, or use your camera.")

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
if "cam_key" not in st.session_state:
    st.session_state.cam_key = 0

# ---- Sidebar
with st.sidebar:
    st.header("About")
    st.markdown(COLLEGE_INFO)
    st.markdown(
        "This chatbot is powered by **Google Gemini**. It can answer questions, "
        "read photos, PDFs and text files, and use live web search when available."
    )
    st.info("AI can make mistakes. Please verify important information.")
    if st.button("🗑️ New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def show_files(files):
    for f in files:
        if f["mime"].startswith("image/"):
            st.image(f["data"], width=250)
        else:
            st.caption(f"📎 {f['name']}")


# ---- Show history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        show_files(m.get("files", []))
        st.markdown(m["content"])

# ---- Example questions (only when chat is empty)
if not st.session_state.messages:
    st.write("**Try asking:**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = q
            st.rerun()

# ---- Camera (photo is attached to your next message)
with st.expander("📷 Use camera"):
    cam = st.camera_input(
        "Take a photo, then type your question below",
        key=f"cam{st.session_state.cam_key}",
    )


def file_to_part(f):
    mime = f["mime"]
    if mime.startswith("image/") or mime == "application/pdf":
        return types.Part.from_bytes(data=f["data"], mime_type=mime)
    text = f["data"].decode("utf-8", errors="ignore")[:30000]
    return types.Part(text=f"[Content of file {f['name']}]\n{text}")


def build_contents():
    msgs = st.session_state.messages[-20:]
    # keep files only for the last 2 messages that had them (saves quota)
    with_files = [i for i, m in enumerate(msgs) if m["role"] == "user" and m.get("files")][-2:]
    contents = []
    for i, m in enumerate(msgs):
        role = "user" if m["role"] == "user" else "model"
        parts = []
        if i in with_files:
            parts += [file_to_part(f) for f in m["files"]]
        parts.append(types.Part(text=m["content"]))
        contents.append(types.Content(role=role, parts=parts))
    return contents


def build_system_prompt():
    now = datetime.now(IST).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        SYSTEM_PROMPT
        + f"\n\nThe current date and time is {now}. Use this whenever the user asks "
        "about today's date, the day or the time. For news and current events, rely "
        "on web search results when they are available. If you cannot search, say "
        "that you cannot access live news right now instead of guessing."
    )


def stream_reply(info):
    contents = build_contents()
    system = build_system_prompt()
    with_search = types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(google_search=types.GoogleSearch())],
    )
    plain = types.GenerateContentConfig(system_instruction=system)

    started = False
    try:
        for chunk in client.models.generate_content_stream(
            model=MODEL, contents=contents, config=with_search
        ):
            if chunk.text:
                started = True
                yield chunk.text
        info["search"] = True
    except errors.APIError:
        if started:
            raise
        # search failed or is over its quota -> answer without it
        info["search"] = False
        for chunk in client.models.generate_content_stream(
            model=MODEL, contents=contents, config=plain
        ):
            if chunk.text:
                yield chunk.text


# ---- Input
chat_value = st.chat_input(
    "Type your question here...",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp", "pdf", "txt", "md", "csv", "py"],
)

text = ""
uploaded = []
if st.session_state.pending:
    text = st.session_state.pending
    st.session_state.pending = None
elif chat_value:
    text = (chat_value["text"] or "").strip()
    uploaded = list(chat_value["files"] or [])

if text or uploaded:
    # collect attachments (uploads + camera photo)
    files = []
    skipped = False
    for u in uploaded:
        data = u.getvalue()
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            skipped = True
            continue
        mime = u.type or mimetypes.guess_type(u.name)[0] or "text/plain"
        files.append({"name": u.name, "data": data, "mime": mime})
    used_camera = False
    if cam is not None:
        files.append({"name": "camera_photo.jpg", "data": cam.getvalue(), "mime": "image/jpeg"})
        used_camera = True
    files = files[:MAX_FILES_PER_MESSAGE]

    if skipped:
        st.warning(f"Files larger than {MAX_FILE_MB} MB were skipped.")

    if not text:
        text = "Please describe and explain this file."

    if st.session_state.count >= MAX_MESSAGES_PER_VISITOR:
        st.warning("You have reached the message limit for this session. Thank you for trying the chatbot!")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": text, "files": files})
    st.session_state.count += 1
    with st.chat_message("user"):
        show_files(files)
        st.markdown(text)

    with st.chat_message("assistant"):
        info = {"search": True}
        try:
            reply = st.write_stream(stream_reply(info))
            st.session_state.messages.append({"role": "assistant", "content": reply})
            if not info["search"]:
                st.caption("ℹ️ Live web search was unavailable for this answer, so it may not include the latest news.")
        except errors.APIError as e:
            st.session_state.messages.pop()
            if getattr(e, "code", None) == 429:
                st.error("The chatbot is busy or has reached its free daily limit. Please try again later.")
            else:
                st.error("Something went wrong. Please try again.")
        except Exception:
            st.session_state.messages.pop()
            st.error("Something went wrong. Please try again.")

    if used_camera:
        # reset the camera widget so the old photo is not attached again
        st.session_state.cam_key += 1
