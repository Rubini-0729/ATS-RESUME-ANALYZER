import streamlit as st
import PyPDF2
import re
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from fpdf import FPDF

# Ensure page config is the very first st command
st.set_page_config(page_title="🤖 AI ATS Resume Analyzer", page_icon="📄", layout="wide")

# Custom CSS for Modern UI with Gradient background
css = """
<style>
/* Base background gradient */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
    color: #ffffff;
}

/* Header transparency */
[data-testid="stHeader"] {
    background-color: transparent !important;
}

/* Text colors globally */
.stMarkdownContainer, .stText, h1, h2, h3, p, span, label {
    color: #ffffff !important;
}

/* Target file uploader text specifically */
[data-testid="stFileUploadDropzone"] div div::before {
    color: white;
}

/* Cards for results */
.card {
    background-color: rgba(255, 255, 255, 0.05);
    border-radius: 15px;
    padding: 25px;
    margin: 15px 0px;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    transition: transform 0.3s ease-in-out;
}
.card:hover {
    transform: translateY(-5px);
}

/* Big metric text */
.metric-value {
    font-size: 3.5rem;
    font-weight: 800;
    background: -webkit-linear-gradient(45deg, #FF6B6B, #FF8E53);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
}

/* Progress bar styling */
.stProgress > div > div > div > div {
    background-image: linear-gradient(to right, #FF6B6B , #FF8E53);
}

/* Button restyling */
.stButton > button {
    background: linear-gradient(45deg, #FF6B6B, #FF8E53);
    color: white !important;
    font-weight: bold;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    transition: all 0.3s ease-in-out;
}
.stButton > button:hover {
    opacity: 0.85;
    transform: scale(1.02);
    box-shadow: 0 4px 10px rgba(255, 107, 107, 0.4);
}
</style>
"""
st.markdown(css, unsafe_allow_html=True)

# Predefined skills database (Extensive list for better extraction)
SKILLS_DB = [
    'python', 'java', 'c++', 'c', 'c#', 'sql', 'nosql', 'mongodb', 'postgresql', 'mysql', 'sqlite',
    'html', 'css', 'javascript', 'typescript', 'react', 'angular', 'vue.js', 'vue', 'node.js', 'node',
    'express.js', 'django', 'flask', 'fastapi', 'spring boot', 'ruby on rails', 'ruby', 'php', 'laravel',
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'github', 'gitlab', 'ci/cd', 'terraform',
    'machine learning', 'deep learning', 'nlp', 'computer vision', 'tensorflow', 'pytorch', 'keras',
    'scikit-learn', 'pandas', 'numpy', 'matplotlib', 'seaborn', 'power bi', 'tableau', 'excel',
    'agile', 'scrum', 'jira', 'confluence', 'communication', 'leadership', 'problem solving',
    'teamwork', 'time management', 'project management', 'data analysis', 'data engineering',
    'big data', 'hadoop', 'spark', 'kafka', 'streamlit', 'linux', 'bash', 'shell scripting'
]

# ---- HELPER FUNCTIONS ----

def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def clean_text(text):
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s.\-#]', '', text)
    return text.lower()

def extract_skills(text):
    found_skills = set()
    for skill in SKILLS_DB:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text):
            found_skills.add(skill.title())
    return found_skills

def calculate_match_score(resume_text, job_desc_text):
    if not resume_text or not job_desc_text:
        return 0.0
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_desc_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(similarity * 100, 2)

def extract_experience(text):
    exp_matches = re.findall(r'(\d+)\+?\s*years?\s*of\s*experience', text, re.IGNORECASE)
    if exp_matches:
        max_years = max([int(m) for m in exp_matches])
        return f"{max_years}+ Years"
    return "Not explicitly stated"

def create_wordcloud(text):
    wordcloud = WordCloud(width=800, height=400, background_color='rgba(0,0,0,0)', 
                          colormap='YlOrRd', max_words=75).generate(text)
    fig, ax = plt.subplots(figsize=(10, 5), facecolor='none')
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    fig.patch.set_alpha(0.0)
    return fig

def generate_pdf_report(score, resume_skills, missing_skills, experience):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=16, style='B')
    pdf.cell(200, 10, txt="AI ATS Resume Analyzer - Match Report", ln=1, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(200, 10, txt=f"Overall ATS Match Score: {score}%", ln=1)
    pdf.cell(200, 10, txt=f"Detected Experience: {experience}", ln=1)
    pdf.ln(5)
    
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(200, 10, txt="Skills Found in Resume:", ln=1)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, txt=", ".join(resume_skills) if resume_skills else "None")
    pdf.ln(5)
    
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(200, 10, txt="Missing Skills (Consider Adding to Resume):", ln=1)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, txt=", ".join(missing_skills) if missing_skills else "None")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        pdf.output(tmp.name)
        with open(tmp.name, "rb") as f:
            return f.read()

# ---- APP LAYOUT ----

# Initialize Session State
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False
if 'results' not in st.session_state:
    st.session_state.results = {}

st.title("🚀 Advanced AI-Powered ATS Analyzer")
st.markdown("Unlock the potential of your resume. Simply upload your PDF resume and paste the job description to get a detailed ATS match analysis, missing skills, and a personalized improvement report.")

col1, col2 = st.columns([1, 1.5])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📥 Data Input")
    uploaded_file = st.file_uploader("Upload Resume (PDF format)", type=["pdf"])
    job_desc = st.text_area("Paste the Job Description Here", height=250)
    
    analyze_btn = st.button("✨ Analyze My Resume", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

if analyze_btn:
    if uploaded_file and job_desc.strip():
        with st.spinner('🤖 AI is reading and analyzing your resume... ⏳'):
            resume_raw = extract_text_from_pdf(uploaded_file)
            resume_clean = clean_text(resume_raw)
            jd_clean = clean_text(job_desc)
            
            score = calculate_match_score(resume_clean, jd_clean)
            resume_skills = extract_skills(resume_clean)
            jd_skills = extract_skills(jd_clean)
            
            missing_skills = jd_skills - resume_skills
            experience = extract_experience(resume_raw)
            
            st.session_state.results = {
                'score': score,
                'resume_skills': resume_skills,
                'jd_skills': jd_skills,
                'missing_skills': missing_skills,
                'experience': experience,
                'resume_clean': resume_clean
            }
            st.session_state.analyzed = True
    else:
        st.warning("Please upload a resume and provide a job description to proceed.")

if st.session_state.analyzed:
    res = st.session_state.results
    
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📊 Analysis Results")
        
        score_col, exp_col = st.columns(2)
        with score_col:
            st.markdown(f'<div class="metric-value">{res["score"]}%</div>', unsafe_allow_html=True)
            st.markdown("**ATS Match Score**")
            st.progress(int(res['score']))
            
        with exp_col:
            st.markdown(f'<div class="metric-value" style="font-size: 2.2rem; margin-top: 15px;">{res["experience"]}</div>', unsafe_allow_html=True)
            st.markdown("**Detected Experience Indicator**")
            
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("💡 Technical Skill Extraction")
    sc1, sc2 = st.columns(2)
    
    with sc1:
        st.markdown("✅ **Matched Skills (Found in Resume)**")
        if res['resume_skills']:
            skills_html = " ".join([f"<span style='background:rgba(46, 204, 113, 0.2); color:#2ecc71; padding:4px 10px; border-radius:15px; margin:4px; display:inline-block; font-weight:bold;'>{s}</span>" for s in res['resume_skills']])
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.info("No common tech skills found. Check keyword phrasing.")
            
    with sc2:
        st.markdown("⚠️ **Missing Skills (From Job Description)**")
        if res['missing_skills']:
            skills_html = " ".join([f"<span style='background:rgba(231, 76, 60, 0.2); color:#ff6b6b; padding:4px 10px; border-radius:15px; margin:4px; display:inline-block; font-weight:bold;'>{s}</span>" for s in res['missing_skills']])
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.success("Excellent! You've listed all the core skills we looked for.")
            
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Bottom Layout
    bot_col1, bot_col2 = st.columns([1, 1])
    
    with bot_col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📝 AI Suggestions")
        if res['score'] >= 80:
            st.success("Your resume is highly optimized! Focus on quantifiable achievements during interviews.")
        elif res['score'] >= 50:
            st.warning("Moderate match. Try integrating some of the missing skills naturally into your experience bullet points.")
            if res['missing_skills']:
                st.markdown(f"**Quick tip:** Consider adding: **{', '.join(list(res['missing_skills'])[:3])}**")
        else:
            st.error("Low match. Your resume needs significant tailoring for this specific role. Review the missing keywords and ensure they appear in your work history or skill section.")
        
        st.markdown("---")
        pdf_bytes = generate_pdf_report(res['score'], res['resume_skills'], res['missing_skills'], res['experience'])
        st.download_button(
            label="📄 Download Detailed PDF Report",
            data=pdf_bytes,
            file_name="ATS_Feedback_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
    with bot_col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("☁️ Resume Word Cloud")
        if len(res['resume_clean'].split()) > 10:
            fig = create_wordcloud(res['resume_clean'])
            st.pyplot(fig)
        else:
            st.info("Not enough text extracted to generate a word cloud.")
        st.markdown('</div>', unsafe_allow_html=True)
