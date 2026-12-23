import json
import urllib.error
import urllib.request
from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st

from common import MAX_GRADE, get_model
from student_view import predicted_students

MODEL = "gemini-3.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
MAX_QUESTIONS = 10  # per browser session, to protect the free quota
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def make_timetable(subjects, weak, days, hours, start):
    """50 minute sessions with 10 minute breaks. Weak subjects get twice the time."""
    weights = {s: 2 if s in weak else 1 for s in subjects}
    credit = dict.fromkeys(subjects, 0)
    rows = []
    for day in days:
        clock = datetime.combine(date.today(), start)
        for _ in range(hours):
            for s in subjects:
                credit[s] += weights[s]
            pick = max(subjects, key=lambda s: credit[s])
            credit[pick] -= sum(weights.values())
            end = clock + timedelta(minutes=50)
            rows.append({"Day": day, "Time": f"{clock:%H:%M} - {end:%H:%M}", "Subject": pick})
            clock += timedelta(hours=1)
    return pd.DataFrame(rows)


def get_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


def ask_ai(key, prompt):
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    request = urllib.request.Request(
        URL, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key}
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            reply = json.load(response)
        parts = reply["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts), None
    except urllib.error.HTTPError as e:
        if e.code == 429:
            return None, "The free limit has been reached. Please try again later."
        return None, f"The AI service returned error {e.code}. Check the API key and model name."
    except Exception:
        return None, "Could not get an answer from the AI service. Please try again."


st.title("Study assistant")
st.write("Make a weekly timetable, then ask the AI how to study.")

# Optional: use the grades of a predicted student. Names are never sent to the AI.
grades = ""
students = predicted_students()
if students:
    options = ["None"] + list(students)
    sent = st.session_state.pop("study_student", None)  # picked on the Class upload page
    if sent in options:
        st.session_state["study_choice"] = sent
        st.session_state.pop("advice", None)
    choice = st.selectbox("Base advice on a predicted student (optional)", options, key="study_choice")
    if choice != "None":
        values = students[choice]
        A = get_model()
        pred = float(A["model"].predict(pd.DataFrame([values])[list(A["feature_means"].index)])[0])
        pred = min(max(pred, 0), MAX_GRADE)
        grades = (f"First period grade {values['grade_1']:g}/20, second {values['grade_2']:g}/20, "
                  f"predicted final {pred:.1f}/20.")

typed = st.text_input("Subjects, separated by commas", placeholder="Maths, English, Physics")
subjects = list(dict.fromkeys(s.strip() for s in typed.split(",") if s.strip()))
if not subjects:
    st.info("Enter your subjects to begin.")
    st.stop()

weak = st.multiselect("Which ones are hardest for you?", subjects)
days = st.multiselect("Study days", DAYS, default=DAYS[:6])
c1, c2, c3 = st.columns(3)
hours = c1.slider("Hours per day", 1, 6, 2)
start = c2.time_input("Start time", time(17, 0))
exam = c3.date_input("Exam date", date.today() + timedelta(days=30), min_value=date.today())
if not days:
    st.warning("Choose at least one study day.")
    st.stop()

plan = make_timetable(subjects, weak, days, hours, start)
left = (exam - date.today()).days
st.subheader("Your weekly timetable")
st.caption(f"{left} days until the exam. Each session is 50 minutes, then a 10 minute break.")
grid = plan.pivot(index="Time", columns="Day", values="Subject")[[d for d in DAYS if d in days]]
st.dataframe(grid.sort_index(), width="stretch")
st.download_button("Download timetable (CSV)", plan.to_csv(index=False), "timetable.csv", "text/csv")

st.subheader("Ask the AI")
key = get_key()
if not key:
    st.info("The AI is not set up yet. Add GEMINI_API_KEY in the app's Secrets. "
            "The timetable works without it.")
    st.stop()

question = st.text_area("Your question", "How should I study these subjects this week?",
                        max_chars=500)
st.caption("Do not type names or personal details. AI suggestions can be wrong.")
asked = st.session_state.get("questions_asked", 0)
if st.button("Get advice", type="primary", disabled=asked >= MAX_QUESTIONS):
    prompt = (
        "You are a study coach for a school student. Give short, practical advice in simple "
        "language. Reply in the language of the question. Do not promise any grade.\n"
        f"Subjects: {', '.join(subjects)}. Hardest: {', '.join(weak) or 'not said'}. "
        f"Days until exam: {left}. Study days: {', '.join(days)}, {hours} hour(s) a day. {grades}\n"
        f"Timetable:\n{plan.to_csv(index=False)}\n"
        f"Question: {question}"
    )
    with st.spinner("Thinking..."):
        answer, error = ask_ai(key, prompt)
    st.session_state["questions_asked"] = asked + 1
    st.session_state["advice"] = answer
    if error:
        st.error(error)
if st.session_state.get("advice"):
    st.markdown(st.session_state["advice"])
if asked >= MAX_QUESTIONS:
    st.caption("You have reached the question limit for this session.")
