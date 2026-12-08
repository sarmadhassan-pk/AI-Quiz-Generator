import json
import os
import re
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("AI Quiz Generator")
st.caption("Generate interactive multiple-choice quizzes powered by Groq.")

# Free-tier text generation models on GroqCloud
FREE_MODELS = {
    "OpenAI GPT-OSS 20B (Fastest)": "openai/gpt-oss-20b",
    "OpenAI GPT-OSS 120B (Higher Quality)": "openai/gpt-oss-120b",
    "Qwen 3.8 27B": "qwen/qwen3.8-27b",
}


def extract_json(text: str) -> dict:
    """Parse JSON from the model response, stripping markdown fences if present."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return json.loads(cleaned)


def generate_quiz(api_key: str, model: str, topic: str, difficulty: str, num_questions: int) -> list:
    client = Groq(api_key=api_key)

    prompt = f"""
Create a {difficulty.lower()}-level multiple-choice quiz about "{topic}" with exactly {num_questions} questions.
Return ONLY valid JSON with this exact structure:
{{
  "questions": [
    {{
      "question": "Question text here",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Exact text of the correct option from options",
      "explanation": "Brief 1-2 sentence explanation of why this answer is correct."
    }}
  ]
}}
Ensure each question has exactly 4 distinct options and "answer" matches one of those options verbatim.
""".strip()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful quiz generator that outputs strict JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.5,
        max_completion_tokens=2048,
    )

    data = extract_json(response.choices[0].message.content)
    return data.get("questions", [])


# Sidebar configuration
with st.sidebar:
    st.header("Settings")
    env_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API Key",
        value=env_key,
        type="password",
        help="Create a free key at console.groq.com/keys or set GROQ_API_KEY in a .env file.",
    )
    selected_label = st.selectbox("Free Model", list(FREE_MODELS.keys()))
    model_id = FREE_MODELS[selected_label]

# Initialize session state
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "submitted" not in st.session_state:
    st.session_state.submitted = False

# Quiz generation form
with st.form("quiz_form"):
    topic = st.text_input("Quiz Topic", placeholder="e.g., Python Decorators, Solar System, World War II")
    col1, col2 = st.columns(2)
    with col1:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    with col2:
        num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)

    generate_btn = st.form_submit_button("Generate Quiz", use_container_width=True)

if generate_btn:
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not topic.strip():
        st.warning("Please enter a quiz topic.")
    else:
        with st.spinner("Generating your quiz..."):
            try:
                questions = generate_quiz(api_key, model_id, topic.strip(), difficulty, num_questions)
                if not questions:
                    st.error("No questions were returned. Try a different topic or model.")
                else:
                    st.session_state.quiz = questions
                    st.session_state.submitted = False
            except Exception as exc:
                st.error(f"Error generating quiz: {exc}")

# Display interactive quiz
if st.session_state.quiz:
    st.subheader(f"Quiz: {topic} ({difficulty})")
    user_answers = {}

    for idx, q in enumerate(st.session_state.quiz):
        st.markdown(f"**{idx + 1}. {q['question']}**")
        user_answers[idx] = st.radio(
            label=f"Select an answer for question {idx + 1}",
            options=q["options"],
            key=f"q_{idx}",
            index=None,
            label_visibility="collapsed",
        )

    if st.button("Submit Quiz", type="primary", use_container_width=True):
        st.session_state.submitted = True

    if st.session_state.submitted:
        score = 0
        st.divider()
        st.subheader("Results")

        for idx, q in enumerate(st.session_state.quiz):
            chosen = user_answers.get(idx)
            correct = q["answer"]
            if chosen == correct:
                score += 1
                st.success(f"Q{idx + 1}: Correct! ({correct})")
            else:
                st.error(f"Q{idx + 1}: Incorrect. Your answer: {chosen or 'None'} | Correct answer: {correct}")
            if q.get("explanation"):
                st.caption(q["explanation"])

        st.metric("Final Score", f"{score} / {len(st.session_state.quiz)}")