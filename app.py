import streamlit as st
import pickle
import re
import PyPDF2
import pandas as pd
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="AI Resume Analyzer Pro", layout="wide")

# ---------------- LOAD ---------------- #
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
jobs_df = pd.read_csv("jobs.csv")

stop_words = set(stopwords.words('english'))

# ---------------- SKILLS ---------------- #
skills_list = [
    "python","java","c++","sql","excel","machine learning","deep learning",
    "tensorflow","keras","pandas","numpy","power bi","tableau","data analysis",
    "nlp","aws","azure","html","css","javascript","react"
]

# ---------------- CLEAN ---------------- #
def clean_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    return " ".join([w for w in text.split() if w not in stop_words])

# ---------------- PDF ---------------- #
def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# ---------------- SKILLS ---------------- #
def extract_skills(text):
    text = text.lower()
    return [skill for skill in skills_list if skill in text]

# ---------------- SECTION ANALYSIS ---------------- #
def analyze_sections(text):
    text = text.lower()
    sections = {
        "Education": ["education","degree","university"],
        "Experience": ["experience","company","intern"],
        "Projects": ["project","developed","built"],
        "Skills": ["skills","tools","technologies"]
    }
    return {k: ("✅" if any(w in text for w in v) else "❌") for k,v in sections.items()}

# ---------------- ATS SCORE ---------------- #
def calculate_score(skills, text):
    score = min(len(skills)*4, 40)

    wc = len(text.split())
    score += 20 if wc > 300 else 15 if wc > 200 else 10 if wc > 100 else 0

    keywords = ["experience","project","team","analysis","developed"]
    score += min(sum(1 for k in keywords if k in text)*3, 20)

    tech = ["python","sql","machine learning","api"]
    score += min(sum(1 for t in tech if t in text)*3, 20)

    return min(score,100)

# ---------------- SMART AI-LIKE FEEDBACK ---------------- #
def smart_feedback(score, skills, sections, top_role):
    feedback = []

    if score < 50:
        feedback.append(f"🚨 Your resume is weak for {top_role} roles. It lacks depth and strong content.")
    elif score < 75:
        feedback.append(f"⚠️ Your resume is average for {top_role}. You need stronger impact and clarity.")
    else:
        feedback.append(f"🔥 Your resume is strong for {top_role} roles.")

    if len(skills) < 5:
        feedback.append("Add more technical skills to strengthen your profile.")

    if sections["Projects"] == "❌":
        feedback.append("Projects section is missing — this is critical for hiring.")

    if sections["Experience"] == "❌":
        feedback.append("Add internships or work experience.")

    feedback.append("Use measurable results (e.g., improved performance by 30%).")
    feedback.append("Keep formatting clean and ATS-friendly (no images, proper headings).")

    return feedback

# ---------------- JOB MATCH ---------------- #
jobs_df["clean"] = jobs_df["Description"].apply(clean_text)
job_vectors = vectorizer.transform(jobs_df["clean"])

# ---------------- UI ---------------- #
st.title("🚀 AI Resume Analyzer Pro (Offline AI)")
st.caption("Smart ATS + AI-like Resume Insights")

file = st.file_uploader("📄 Upload Resume", type=["pdf"])
jd = st.text_area("📌 Paste Job Description (Optional)")

if file:
    if st.button("Analyze Resume"):

        text = extract_text_from_pdf(file)
        clean = clean_text(text)
        vec = vectorizer.transform([clean])

        sim = cosine_similarity(vec, job_vectors)[0]
        idx = sim.argsort()[::-1][:5]

        top = jobs_df.iloc[idx]
        scores = sim[idx]

        skills = extract_skills(text)
        score = calculate_score(skills, text)
        sections = analyze_sections(text)

        top_role = top.iloc[0]["Job_Role"]
        feedback = smart_feedback(score, skills, sections, top_role)

        col1, col2 = st.columns(2)

        # LEFT SIDE
        with col1:
            st.subheader("🎯 Top Career Matches")
            for i in range(len(top)):
                st.write(f"{i+1}. {top.iloc[i]['Job_Role']} ({round(scores[i]*100,2)}%)")

            st.subheader("📊 Resume Score")
            st.progress(score/100)
            st.write(f"{score}/100")

            # Improved chart
            fig, ax = plt.subplots()
            ax.barh(top["Job_Role"], scores)
            ax.set_title("Match Strength")
            ax.invert_yaxis()
            st.pyplot(fig)

        # RIGHT SIDE
        with col2:
            st.subheader("🛠 Skills")
            st.write(", ".join(skills))

            st.subheader("📂 Section Analysis")
            for k,v in sections.items():
                st.write(f"{k}: {v}")

            st.subheader("🤖 AI-like Feedback")
            for f in feedback:
                st.write("•", f)

        # JOB MATCH
        if jd:
            jd_vec = vectorizer.transform([clean_text(jd)])
            match = cosine_similarity(vec, jd_vec)[0][0]*100

            st.subheader("🎯 Job Match Score")
            st.progress(match/100)
            st.write(f"{round(match,2)}% match")

            missing = [w for w in jd.lower().split() if w not in text.lower()]

            st.subheader("⚠️ Missing Keywords")
            st.write(", ".join(missing[:10]))

        # DOWNLOAD REPORT
        report = f"""
Score: {score}
Top Role: {top_role}
Skills: {skills}
Sections: {sections}
"""
        st.download_button("📥 Download Report", report, "report.txt")