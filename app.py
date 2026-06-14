#Importing libraries
import streamlit as st #use for UI
from PyPDF2 import PdfReader #use to read pdf
import pandas as pd #use for dataframes
import plotly.graph_objects as go #use for advance graphs
import plotly.express as px #for bar graph
from sentence_transformers import SentenceTransformer #combine different words having similar meaning
from sklearn.metrics.pairwise import cosine_similarity #use to find cosine similarity between text data

st.set_page_config(page_title="Universal AI Resume Analyzer Pro", page_icon="🚀", layout="wide") #setup webpage url details

st.markdown("""
<style>
.stApp{background:#0f172a;color:white;} #set background color to blue
h1,h2,h3{color:#00FFB2;} #headings got green color
[data-testid="metric-container"]{ #create box outside keywords like skills ml,docker etc and set colors etc stored in form of metrices
background:rgba(255,255,255,0.05);
border-radius:15px;
padding:15px;
}
</style>
""", unsafe_allow_html=True) #allow streamlit to render html,css

@st.cache_resource
def load_model(): #load  ai model 
    return SentenceTransformer("all-MiniLM-L6-v2") #convert text to numerical vectors for embedding & reload model after each refresh

model = load_model()

ROLE_MAP = { #predefined dictionary in python used to identify role on basis of keywords in resume
    "AI/ML":["machine learning","deep learning","nlp","tensorflow","pytorch","computer vision","llm","python","sql","pandas"],
    "Data Science":["pandas","numpy","statistics","tableau","power bi","sql","data analysis"],
    "Frontend":["html","css","javascript","react","angular","vue","bootstrap"],
    "Backend":["django","flask","spring","nodejs","express","api","mongodb","sql"],
    "Full Stack":["react","nodejs","mongodb","express","full stack"],
    "DevOps":["docker","kubernetes","aws","azure","gcp","linux","jenkins","terraform"],
    "Cyber Security":["siem","soc","ethical hacking","penetration testing","firewall"],
    "Cloud":["aws","azure","gcp","cloud"],
    "Mobile":["android","flutter","kotlin","swift","react native"],
    "UI/UX":["figma","wireframe","prototype","user research"],
    "Business Analyst":["stakeholder","requirement gathering","business analysis","jira"],
    "Project Manager":["agile","scrum","jira","project planning"],
    "Digital Marketing":["seo","sem","google ads","social media marketing"],
    "Content Writer":["copywriting","content writing","blog writing"],
    "Sales":["salesforce","crm","lead generation","business development"],
    "HR":["recruitment","talent acquisition","employee engagement","hr operations"],
    "Finance":["accounting","auditing","taxation","financial analysis","excel"],
    "Customer Support":["customer service","technical support","client support"],
    "Education":["teaching","curriculum","training"],
    "Healthcare":["patient care","clinical","medical records"]
}

SKILLS = set() #create empty set 
for v in ROLE_MAP.values(): #return all skills available in roll_map dictionary
    SKILLS.update(v) #store skills fetched to set name skills

st.title("🚀 Universal AI Resume Analyzer Pro") #show main heading of app

resume = st.file_uploader("Upload Resume PDF", type=["pdf"]) #read pdf given by user and store in resume allow pdf only
jd = st.text_area("Paste Job Description", height=200) #create textarea for job description

if resume and jd:  #only run if jd-job description + resume present
    reader = PdfReader(resume) #read content of pdf
    text = "" #empty string later store what it read from pdf
    for page in reader.pages: #loop traverse all resume pages
        c = page.extract_text() #extract all text read to variable c
        if c: #it check text found or not
            text += c #if found then assign pdf text to text variable
    if not text.strip(): #if text not found in variable text
        st.error("No readable text found") #show mannual error no text 
        st.stop() #program terminates here

    text_lower = text.lower()  #convert all read text from pdf to lower case
    jd_lower = jd.lower()  #convert job description to lower case

    detected_role = "General" #if no job role identified then put role in general
    best = 0 # set score=0 it update while each skill detection

    for role, skills in ROLE_MAP.items(): #fetch skills-value,roll-key from roll_map dictionary
        score = sum(skill in jd_lower for skill in skills) #check skill present in jd,checck skill present in roll_map #update score if skill match in jd and skills
        if score > best: #if score is greater then best
            best = score #then score =best then new score is best
            detected_role = role #by default general but updated after loop

    with st.spinner("Analyzing Resume..."): 
        resume_emb = model.encode([text]) #convert resume text to vectors or numbers
        jd_emb = model.encode([jd]) #convert jobd text to vectors

        raw_similarity = cosine_similarity( #measure cosine similarity between both job description and text of pdf
            resume_emb,
            jd_emb
        )[0][0]

        semantic_score = min( #convert text similarity score to percentage
            100,
            max(
                0,
                ((raw_similarity - 0.30) / 0.50) * 100
            )
        )

    resume_skills = {s for s in SKILLS if s in text_lower} #store skills found in resume
    jd_skills = {s for s in SKILLS if s in jd_lower} #store skills found in job description

    matched = resume_skills.intersection(jd_skills) #finding common skills in resume and job description
    missing = list(jd_skills - resume_skills) #missing skills in both

# MANAGE KEYWORD MATCHING SCORE
    if jd_skills: 
        keyword_score = (len(matched) / len(jd_skills)) * 100 #if job descriptions skills/matched no. of skills * 100=50
    else:
        keyword_score = 50 #else if no skills match then still 50 score to prevent divsion error
    skill_ratio = len(matched) / max(len(jd_skills), 1) #finding score not in percentage but in decimal
    if skill_ratio >= 0.90: #if skillration greater then 0.90 means 90% skill match  
        keyword_score += 10 #give bonus +10
    elif skill_ratio >= 0.75: #if 0.75 means 75-89 then +5 bonus
        keyword_score += 5

    keyword_score = min(100, keyword_score) #if score exceed 100 then make it 100
    ats_score = 0 #ats by default 0

    ats_rules = { #increase ats score by following if found this keywords in resume
        "project":15,
        "projects":15,
        "experience":20,
        "internship":15,
        "linkedin":10,
        "github":10,
        "certification":10,
        "certifications":10,
        "education":5
    }

    for k,v in ats_rules.items(): #update score of ats k=key eg-project v=value eg-15
        if k in text_lower: #convert to lower case
            ats_score += v #assign score of v to ats score

    ats_score = min(100, ats_score) #if ats exceed 100 then make it 100

    match_score = round( #combine semantic score + keywords score + ats score ,round upto 2 digits
        semantic_score * 0.40 +
        keyword_score * 0.45 +
        ats_score * 0.15,
        2
    )

    if match_score >= 85:  #score > 85 strong
        verdict = "🟢 Strong Match"
    elif match_score >= 50: #score>55 average
        verdict = "🟡 Average Match"
    else:
        verdict = "🔴 Weak Match" #else weak

    col1,col2,col3,col4 = st.columns(4) #divide screen to 4 equal parts

    col1.metric("Role", detected_role) #show detected job role
    col2.metric("Match Score", f"{match_score}%") #show matching score overall
    col3.metric("Matched Skills", len(matched)) #show matched skills
    col4.metric("Verdict", verdict) #show verdict of ai model

    st.subheader("📊 Score Breakdown") #show subheading

    a,b,c = st.columns(3) #show 3 columns
    a.metric("Semantic", round(semantic_score,1)) #semantic score in percentage
    b.metric("Skills", round(keyword_score,1)) #skills match in percentage
    c.metric("ATS", round(ats_score,1)) #ats score in percentage

    gauge = go.Figure(go.Indicator( #use to create speedometer like chart
        mode="gauge+number",#gauge chart with numbers
        value=match_score, #value set as per match_score
        title={"text":"Resume Compatibility"}, #chart title
        gauge={ 
            "axis":{"range":[0,100]}, #range of chart 0-100
            "steps":[
                {"range":[0,45],"color":"#ef4444"}, #weak case red color
                {"range":[45,80],"color":"#facc15"}, #average case yellow color
                {"range":[80,100],"color":"#22c55e"} #strong case green color
            ]
        }
    ))

    st.plotly_chart(gauge, use_container_width=True) #show chart on screen

    left,right = st.columns(2) #divide screen to two parts

    with left: #left side show matched skills
        st.subheader("✅ Matched Skills")
        for s in sorted(matched):
            st.success(s)

    with right: #right side show missing skills
        st.subheader("❌ Missing Skills")
        for s in sorted(missing):
            st.warning(s)

    st.subheader("💡 Suggestions") #show suggestions subheading

    suggestions = []

    for s in missing[:10]: #add missing skills to suggestions list
        suggestions.append(f"Add {s}")

    if "linkedin" not in text_lower: #convert to lower case and then append to list for all below cases
        suggestions.append("Add LinkedIn Profile")

    if "github" not in text_lower:
        suggestions.append("Add GitHub Profile")

    if "project" not in text_lower:
        suggestions.append("Add Project Section")

    for tip in suggestions: #all above suggestion will store in tip iterative variable and then shows as info message on screen
        st.info(tip)

    if matched: #if any matched skill found 
        df = pd.DataFrame({
            "Skill": sorted(list(matched)), #show skills that matched 
            "Count":[1]*len(matched) #show count of no. of skills matched
        })

        fig = px.bar(df, x="Skill", y="Count", text_auto=True) #show chart show all matched skills
        st.plotly_chart(fig, use_container_width=True)

    st.success("Analysis Completed Successfully") #print success message
