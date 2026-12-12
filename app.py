import csv
import io
import json
import os
import random
import time

import faiss
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# If you get a "model not found" error, check the current name in Google AI Studio docs
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CHUNK_SIZE = 800
OVERLAP = 150
MAX_SECTIONS = 10  # the summary is split into at most this many parts

st.set_page_config(page_title="Study Assistant", page_icon="📘", layout="wide")

# ---------------- Design ----------------
# Change the colours in :root to restyle the whole app.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Literata:opsz,wght@7..72,400;7..72,600&display=swap');

:root {
    --ink: #1B2559;
    --paper: #F3F5FA;
    --card: #FFFFFF;
    --mark: #FFE24A;
    --mark-soft: #FFF6BF;
    --slate: #5B6488;
    --line: #D9DEEE;
}

.stApp { background: var(--paper); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 860px; padding-top: 3rem; }

/* Type */
h1, h2, h3 {
    font-family: 'Bricolage Grotesque', sans-serif !important;
    color: var(--ink);
    letter-spacing: -0.02em;
}
.stMarkdown p, .stMarkdown li, label, .stCaption {
    font-family: 'Literata', Georgia, serif;
    color: var(--ink);
}
.lede { font-size: 1.1rem; color: var(--slate); max-width: 34rem; margin-bottom: 1.8rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--card);
    border-right: 1px solid var(--line);
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 500;
    color: var(--slate);
}
.stTabs [aria-selected="true"] { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ink); }

/* Inputs */
.stTextInput input {
    background: var(--card);
    border: 1.5px solid var(--line);
    border-radius: 10px;
    color: var(--ink);
    font-family: 'Literata', Georgia, serif;
    padding: 0.7rem 0.9rem;
}
.stTextInput input:focus { border-color: var(--ink); box-shadow: none; }

/* Buttons */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
    background: var(--card);
    color: var(--ink);
    border: 1.5px solid var(--line);
    border-radius: 10px;
    font-family: 'Literata', Georgia, serif;
}
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
    border-color: var(--ink);
    color: var(--ink);
    background: var(--mark-soft);
}
.stButton button:focus-visible { outline: 3px solid var(--mark); }

/* The answer reads like a highlighted study note */
.st-key-answer, .st-key-summary_note {
    background: var(--card);
    border: 1px solid var(--line);
    border-left: 8px solid var(--mark);
    border-radius: 10px;
    padding: 1.2rem 1.6rem;
    margin-top: 1rem;
}
.st-key-answer p, .st-key-answer li, .st-key-summary_note p, .st-key-summary_note li { font-size: 1.05rem; line-height: 1.75; }

/* Flashcards: question side is white, answer side is highlighted */
.st-key-card_front, .st-key-card_back {
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 2rem 1.8rem;
    min-height: 11rem;
    text-align: center;
    margin: 0.6rem 0 0.4rem;
}
.st-key-card_front { background: var(--card); }
.st-key-card_back { background: var(--mark-soft); border-color: #F0DC6A; }
.st-key-card_front p, .st-key-card_back p { font-size: 1.2rem; line-height: 1.6; }

/* Expanders hold summaries and exam answers */
[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
}

/* Page chips */
.sources-label { color: var(--slate); font-size: 0.9rem; margin: 1rem 0 0.2rem; font-family: 'Literata', Georgia, serif; }
.chip {
    display: inline-block;
    padding: 2px 12px;
    margin: 4px 6px 0 0;
    border-radius: 999px;
    background: var(--mark-soft);
    border: 1px solid #F0DC6A;
    color: var(--ink);
    font-size: 0.85rem;
    font-family: 'Literata', Georgia, serif;
}

/* Empty state */
.empty {
    border: 2px dashed var(--line);
    border-radius: 10px;
    padding: 2rem 1.6rem;
    color: var(--slate);
    font-family: 'Literata', Georgia, serif;
    background: rgba(255, 255, 255, 0.6);
}
.empty strong { color: var(--ink); }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- PDF and search (RAG) ----------------
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def read_pdf(file):
    """Return a list of (page_number, text)."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


def make_chunks(pages):
    """Split each page into overlapping chunks and remember the page number."""
    chunks = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            chunks.append({"page": page_no, "text": text[start:start + CHUNK_SIZE]})
            start += CHUNK_SIZE - OVERLAP
    return chunks


def make_sections(pages):
    """Group pages into big sections so the whole PDF can be summarized part by part."""
    total = sum(len(text) for _, text in pages)
    limit = max(6000, total // MAX_SECTIONS + 1)
    sections, buf, first, last = [], "", None, None
    for page_no, text in pages:
        if first is None:
            first = page_no
        buf += f"\n[Page {page_no}]\n{text}"
        last = page_no
        if len(buf) >= limit:
            sections.append({"first": first, "last": last, "text": buf})
            buf, first = "", None
    if buf:
        sections.append({"first": first, "last": last, "text": buf})
    return sections


def build_index(chunks, embedder):
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.array(vectors, dtype="float32"))
    return index


def retrieve(question, index, chunks, embedder, k=4):
    q = embedder.encode([question], normalize_embeddings=True)
    _, ids = index.search(np.array(q, dtype="float32"), k)
    return [chunks[i] for i in ids[0] if i != -1]


def spread_sample(chunks, n):
    """Pick n chunks spread across the whole document (random inside each part)."""
    if len(chunks) <= n:
        return list(chunks)
    size = len(chunks) / n
    return [chunks[int(i * size + random.random() * size)] for i in range(n)]


def get_context(focus, n=10):
    """Text used for flashcards, exam questions and quizzes."""
    if focus.strip():
        hits = retrieve(focus.strip(), st.session_state.index, st.session_state.chunks, embedder, k=n)
    else:
        hits = spread_sample(st.session_state.chunks, n)
    hits = sorted(hits, key=lambda c: c["page"])
    return "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in hits)


# ---------------- Talking to Gemini ----------------
SYSTEM = (
    "You are a study assistant for engineering students. Use ONLY the notes you are given. "
    "Never invent facts. Use simple, clear language that is easy to revise before an exam."
)


def generate(prompt, as_json=False, temperature=0.3):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=temperature,
        response_mime_type="application/json" if as_json else None,
    )
    for attempt in range(2):
        try:
            resp = client.models.generate_content(model=LLM_MODEL, contents=prompt, config=config)
            return resp.text or ""
        except Exception:
            if attempt == 1:
                raise
            time.sleep(3)  # one quick retry, helps with short rate limits


def parse_list(text):
    """Turn the model's JSON reply into a Python list."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            raise
        data = json.loads(text[start:end + 1])
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return data


def ask_llm(question, context_chunks):
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in context_chunks)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say 'Not found in the document.' "
        "Explain in simple points.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return generate(prompt, temperature=0.2) or "The model returned an empty answer. Try rephrasing."


def label_for(first, last):
    return f"Page {first}" if first == last else f"Pages {first} to {last}"


def build_summary(pages):
    sections = make_sections(pages)
    results = []
    bar = st.progress(0.0, text="Starting...")
    for i, sec in enumerate(sections):
        prompt = (
            "Summarize this part of the notes in 4 to 6 simple bullet points. "
            "Keep important terms and definitions.\n\n" + sec["text"]
        )
        results.append({"label": label_for(sec["first"], sec["last"]), "text": generate(prompt)})
        bar.progress((i + 1) / (len(sections) + 1), text=f"Summarized {i + 1} of {len(sections)} parts")
    joined = "\n\n".join(f"{r['label']}:\n{r['text']}" for r in results)
    overall = generate(
        "Using these part-by-part summaries, write the 5 most important points of the whole "
        "document as simple bullet points.\n\n" + joined
    )
    bar.empty()
    return {"overall": overall, "sections": results}


def make_flashcards(context, n):
    prompt = (
        f"Create {n} flashcards from the notes below. Each card tests one important idea, "
        "definition or fact. Keep questions short and answers to 1-3 lines.\n"
        'Return ONLY a JSON list like [{"question": "...", "answer": "..."}].\n\n'
        f"Notes:\n{context}"
    )
    data = parse_list(generate(prompt, as_json=True))
    return [
        {"question": str(d["question"]).strip(), "answer": str(d["answer"]).strip()}
        for d in data
        if isinstance(d, dict) and d.get("question") and d.get("answer")
    ]


MARK_GUIDE = {
    2: "Each answer is short: 2 to 3 lines or 2 key points.",
    5: "Each answer has a one-line intro and 5 to 6 simple bullet points.",
    10: "Each answer is detailed: an introduction, 3 to 4 headed parts with bullet points, and a short conclusion.",
}


def make_exam_questions(context, marks, n):
    prompt = (
        f"Write {n} likely university exam questions worth {marks} marks each, based on the notes below, "
        f"with model answers. {MARK_GUIDE[marks]} Use simple markdown in answers.\n"
        'Return ONLY a JSON list like [{"question": "...", "answer": "..."}].\n\n'
        f"Notes:\n{context}"
    )
    data = parse_list(generate(prompt, as_json=True))
    return [
        {"question": str(d["question"]).strip(), "answer": str(d["answer"]).strip()}
        for d in data
        if isinstance(d, dict) and d.get("question") and d.get("answer")
    ]


def make_quiz(context, n):
    prompt = (
        f"Write {n} multiple-choice questions from the notes below. Each has exactly 4 options "
        "and only one correct option. Make the wrong options believable. "
        'Return ONLY a JSON list like [{"question": "...", "options": ["A", "B", "C", "D"], '
        '"answer_index": 0, "explanation": "one line why"}]. answer_index is the position (0 to 3) '
        "of the correct option.\n\n"
        f"Notes:\n{context}"
    )
    data = parse_list(generate(prompt, as_json=True))
    quiz = []
    for d in data:
        try:
            options = [str(o).strip() for o in d["options"]]
            idx = int(d["answer_index"])
            if d.get("question") and len(options) >= 2 and 0 <= idx < len(options):
                quiz.append(
                    {
                        "question": str(d["question"]).strip(),
                        "options": options,
                        "answer_index": idx,
                        "explanation": str(d.get("explanation", "")).strip(),
                    }
                )
        except (KeyError, TypeError, ValueError):
            continue
    return quiz


def show_error(e):
    st.error("Something went wrong. Check your GEMINI_API_KEY and the model name, then try again.")
    with st.expander("Error details"):
        st.code(str(e))


def make_csv(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Front", "Back"])
    writer.writerows(rows)
    return buf.getvalue()


# ---------------- Session state ----------------
embedder = load_embedder()

GENERATED = ["summary", "cards", "exam", "quiz", "quiz_result", "answer", "pages_used", "error", "last_q"]
st.session_state.setdefault("fc_i", 0)
st.session_state.setdefault("fc_show", False)
st.session_state.setdefault("quiz_id", 0)
st.session_state.setdefault("scores", [])


def use_suggestion(text):
    st.session_state.question = text


def fc_move(step):
    st.session_state.fc_i = (st.session_state.fc_i + step) % len(st.session_state.cards)
    st.session_state.fc_show = False


def fc_flip():
    st.session_state.fc_show = not st.session_state.fc_show


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### Your notes")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded and st.session_state.get("file_name") != uploaded.name:
        with st.spinner("Reading and indexing your PDF..."):
            pages = read_pdf(uploaded)
            chunks = make_chunks(pages)
            st.session_state.pages = pages
            st.session_state.chunks = chunks
            st.session_state.index = build_index(chunks, embedder)
            st.session_state.file_name = uploaded.name
            st.session_state.question = ""
            for key in GENERATED:
                st.session_state[key] = None
            st.session_state.fc_i = 0
            st.session_state.fc_show = False
            st.session_state.scores = []

    if "index" in st.session_state:
        c1, c2 = st.columns(2)
        c1.metric("Pages", len(st.session_state.pages))
        c2.metric("Chunks", len(st.session_state.chunks))
        st.caption(st.session_state.file_name)


# ---------------- Tabs ----------------
def tab_ask():
    st.text_input("Your question", key="question", placeholder="What is the main topic of this document?")

    st.caption("Or try one of these:")
    s1, s2, s3 = st.columns(3)
    s1.button("Main topic", on_click=use_suggestion, args=("What is the main topic of this document?",), use_container_width=True)
    s2.button("Key terms", on_click=use_suggestion, args=("List the key terms in this document with one-line meanings.",), use_container_width=True)
    s3.button("Definitions", on_click=use_suggestion, args=("What are the important definitions in this document?",), use_container_width=True)

    question = (st.session_state.get("question") or "").strip()
    if not question:
        return

    # Only call the API when the question changes (saves your free quota)
    if question != st.session_state.get("last_q"):
        hits = retrieve(question, st.session_state.index, st.session_state.chunks, embedder)
        try:
            with st.spinner("Reading your notes..."):
                st.session_state.answer = ask_llm(question, hits)
            st.session_state.pages_used = sorted({h["page"] for h in hits})
            st.session_state.error = None
        except Exception as e:
            st.session_state.answer = None
            st.session_state.error = str(e)
        st.session_state.last_q = question

    if st.session_state.get("error"):
        show_error(st.session_state.error)
    elif st.session_state.get("answer"):
        with st.container(key="answer"):
            st.markdown(st.session_state.answer)
        chips = "".join(f'<span class="chip">Page {p}</span>' for p in st.session_state.pages_used)
        st.markdown(f'<div class="sources-label">Found on</div>{chips}', unsafe_allow_html=True)


def tab_summary():
    st.write("Summarize the whole PDF, part by part. This makes several AI calls, so it takes a minute.")
    if st.button("Generate summary"):
        try:
            st.session_state.summary = build_summary(st.session_state.pages)
        except Exception as e:
            st.session_state.summary = None
            show_error(e)

    summary = st.session_state.get("summary")
    if summary:
        st.markdown("#### The whole document in 5 points")
        with st.container(key="summary_note"):
            st.markdown(summary["overall"])
        st.markdown("#### Part by part")
        for sec in summary["sections"]:
            with st.expander(sec["label"]):
                st.markdown(sec["text"])
        text = "SUMMARY\n" + summary["overall"] + "\n\n" + "\n\n".join(
            f"{s['label']}\n{s['text']}" for s in summary["sections"]
        )
        st.download_button("Download summary (.txt)", text, file_name="summary.txt")


def tab_flashcards():
    focus = st.text_input("Focus on a topic (optional)", key="fc_focus", placeholder="Leave empty to cover the whole PDF")
    n = st.slider("Number of cards", 5, 20, 10, key="fc_n")
    if st.button("Generate flashcards"):
        try:
            with st.spinner("Making flashcards..."):
                cards = make_flashcards(get_context(focus), n)
            if not cards:
                st.warning("No cards came back. Try again or change the topic.")
            else:
                st.session_state.cards = cards
                st.session_state.fc_i = 0
                st.session_state.fc_show = False
        except Exception as e:
            show_error(e)

    cards = st.session_state.get("cards")
    if cards:
        i = st.session_state.fc_i % len(cards)
        showing_answer = st.session_state.fc_show
        side = "back" if showing_answer else "front"
        st.caption(f"Card {i + 1} of {len(cards)}")
        with st.container(key=f"card_{side}"):
            st.caption("Answer" if showing_answer else "Question")
            st.markdown(cards[i]["answer"] if showing_answer else cards[i]["question"])

        b1, b2, b3 = st.columns(3)
        b1.button("Previous", on_click=fc_move, args=(-1,), use_container_width=True)
        b2.button("Show question" if showing_answer else "Show answer", on_click=fc_flip, use_container_width=True)
        b3.button("Next", on_click=fc_move, args=(1,), use_container_width=True)

        st.download_button(
            "Download as CSV (works with Anki)",
            make_csv([(c["question"], c["answer"]) for c in cards]),
            file_name="flashcards.csv",
        )


def tab_exam():
    c1, c2 = st.columns(2)
    marks = c1.selectbox("Marks per question", [2, 5, 10], index=1, format_func=lambda m: f"{m} marks", key="exam_marks")
    n = c2.slider("Number of questions", 3, 10, 5, key="exam_n")
    focus = st.text_input("Focus on a topic (optional)", key="exam_focus", placeholder="Leave empty to cover the whole PDF")

    if st.button("Generate questions"):
        try:
            with st.spinner("Writing exam questions..."):
                items = make_exam_questions(get_context(focus), marks, n)
            if not items:
                st.warning("No questions came back. Try again or change the topic.")
            else:
                st.session_state.exam = {"marks": marks, "items": items}
        except Exception as e:
            show_error(e)

    exam = st.session_state.get("exam")
    if exam:
        st.markdown(f"#### {len(exam['items'])} questions, {exam['marks']} marks each")
        for i, item in enumerate(exam["items"], start=1):
            with st.expander(f"Q{i}. {item['question']}"):
                st.markdown(item["answer"])
        text = "\n\n".join(
            f"Q{i}. ({exam['marks']} marks) {it['question']}\n{it['answer']}"
            for i, it in enumerate(exam["items"], start=1)
        )
        st.download_button("Download questions (.txt)", text, file_name="exam_questions.txt")


def tab_quiz():
    c1, c2 = st.columns([1, 2])
    n = c1.slider("Questions", 5, 10, 5, key="quiz_n")
    focus = c2.text_input("Focus on a topic (optional)", key="quiz_focus", placeholder="Leave empty to cover the whole PDF")

    if st.button("Generate new quiz"):
        try:
            with st.spinner("Writing quiz questions..."):
                quiz = make_quiz(get_context(focus), n)
            if not quiz:
                st.warning("No questions came back. Try again or change the topic.")
            else:
                st.session_state.quiz_id += 1
                st.session_state.quiz = quiz
                st.session_state.quiz_result = None
        except Exception as e:
            show_error(e)

    quiz = st.session_state.get("quiz")
    if not quiz:
        return

    qid = st.session_state.quiz_id
    with st.form(f"quiz_form_{qid}"):
        for i, item in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {item['question']}**")
            st.radio("Choose one answer", item["options"], index=None, key=f"quiz_{qid}_{i}", label_visibility="collapsed")
        submitted = st.form_submit_button("Submit answers")

    if submitted:
        answers = [st.session_state.get(f"quiz_{qid}_{i}") for i in range(len(quiz))]
        score = sum(1 for a, q in zip(answers, quiz) if a == q["options"][q["answer_index"]])
        st.session_state.quiz_result = {"score": score, "total": len(quiz), "answers": answers}
        st.session_state.scores.append(round(100 * score / len(quiz)))

    result = st.session_state.get("quiz_result")
    if result:
        m1, m2, m3 = st.columns(3)
        m1.metric("This quiz", f"{result['score']} / {result['total']}")
        m2.metric("Best score", f"{max(st.session_state.scores)}%")
        m3.metric("Quizzes taken", len(st.session_state.scores))

        for i, (item, given) in enumerate(zip(quiz, result["answers"]), start=1):
            right = item["options"][item["answer_index"]]
            if given == right:
                st.success(f"Q{i}. Correct: {right}")
            elif given is None:
                st.warning(f"Q{i}. Not answered. Correct answer: {right}")
            else:
                st.error(f"Q{i}. You chose: {given}. Correct answer: {right}")
            if item["explanation"]:
                st.caption(item["explanation"])


# ---------------- Main page ----------------
st.title("Study Assistant")
st.markdown(
    '<p class="lede">Ask questions about your notes, or turn them into summaries, flashcards, '
    "exam questions and quizzes. Everything comes only from your PDF.</p>",
    unsafe_allow_html=True,
)

if "index" not in st.session_state:
    st.markdown(
        '<div class="empty"><strong>No PDF yet.</strong><br>'
        "Upload your notes in the sidebar to get started.</div>",
        unsafe_allow_html=True,
    )
else:
    t_ask, t_sum, t_cards, t_exam, t_quiz = st.tabs(["Ask", "Summary", "Flashcards", "Exam questions", "Quiz"])
    with t_ask:
        tab_ask()
    with t_sum:
        tab_summary()
    with t_cards:
        tab_flashcards()
    with t_exam:
        tab_exam()
    with t_quiz:
        tab_quiz()