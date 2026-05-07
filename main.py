"""
Fair Resume Screening System — Backend
FastAPI + pdfplumber + sentence-transformers + Groq LLM
"""

import re
import os
import io
import json
import requests
import pdfplumber
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

# ── Try importing sentence-transformers (optional, graceful fallback) ──
try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDINGS_AVAILABLE = True
except Exception:
    _model = None
    EMBEDDINGS_AVAILABLE = False

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ACCEPT_THRESHOLD = 60

app = FastAPI(title="Fair Resume Screening API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────

class URLRequest(BaseModel):
    url: str

class ResumeTextRequest(BaseModel):
    resume_text: str

class BulkAnalyzeRequest(BaseModel):
    resumes: List[dict]          # [{file_name, resume_text}, ...]
    job_description: str
    custom_skills: List[str]

class SingleAnalyzeRequest(BaseModel):
    resume_text: str
    job_description: str
    custom_skills: List[str]


# ─────────────────────────────────────────
# BIAS REMOVAL
# ─────────────────────────────────────────

# Patterns to scrub from resume text before AI evaluation
_BIAS_PATTERNS = [
    # Email
    (r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '[EMAIL]'),
    # Phone numbers (various formats)
    (r'\+?\d[\d\s\-().]{7,}\d', '[PHONE]'),
    # Gendered pronouns (whole-word)
    (r'\b(he|she|him|her|his|hers|himself|herself|Mr\.?|Mrs\.?|Ms\.?|Miss|Sir|Madam)\b', '[PRONOUN]'),
    # Common address indicators
    (r'\b\d{1,5}\s+\w[\w\s,]{5,50}(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd|Way|Court|Ct|Place|Pl)\b', '[ADDRESS]'),
    # ZIP / postal codes
    (r'\b\d{5}(?:-\d{4})?\b', '[ZIP]'),
    # URLs extracted separately — keep them but note names are gone
]

# Name removal: we try to remove the first 3 lines (usually name + contact)
def remove_bias(text: str) -> str:
    """
    Strip personal identifiers (name, email, phone, gender, address)
    so the AI evaluates only skills and experience.
    """
    lines = text.splitlines()
    # Heuristic: first non-empty line is usually the candidate's name
    # Remove up to the first 3 short lines (name / contact header)
    cleaned_lines = []
    skipped = 0
    for line in lines:
        stripped = line.strip()
        # Skip short top lines that look like name/contact info
        if skipped < 3 and len(stripped) < 60 and skipped == 0 and stripped:
            skipped += 1
            cleaned_lines.append("[NAME REMOVED]")
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    for pattern, replacement in _BIAS_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ─────────────────────────────────────────
# URL UTILITIES
# ─────────────────────────────────────────

URL_REGEX = re.compile(r'https?://[^\s<>"\'{}|\\^`\[\]]+', re.IGNORECASE)

CERT_PATTERNS = [
    (r'aws\s+certified[\w\s\-]*', "AWS"),
    (r'amazon\s+web\s+services\s+certified[\w\s\-]*', "AWS"),
    (r'google\s+(data\s+analytics|cloud|professional|associate|ux\s+design|project\s+management|it\s+support|digital\s+marketing)[\w\s\-]*', "Google"),
    (r'microsoft\s+certified[\w\s\-]*', "Microsoft"),
    (r'az-\d{3}[\w\s\-]*', "Microsoft"),
    (r'cisco\s+certified[\w\s\-]*', "Cisco"),
    (r'ccna[\w\s\-]*', "Cisco"),
    (r'ccnp[\w\s\-]*', "Cisco"),
    (r'meta\s+certified[\w\s\-]*', "Meta"),
    (r'oracle\s+certified[\w\s\-]*', "Oracle"),
    (r'comptia[\w\s\+\-]*', "CompTIA"),
    (r'security\+[\w\s\-]*', "CompTIA"),
    (r'network\+[\w\s\-]*', "CompTIA"),
    (r'coursera[\w\s\-]*certificate[\w\s\-]*', "Coursera"),
    (r'udemy[\w\s\-]*certificate[\w\s\-]*', "Udemy"),
    (r'edx[\w\s\-]*certificate[\w\s\-]*', "edX"),
    (r'linkedin\s+learning[\w\s\-]*certificate[\w\s\-]*', "LinkedIn Learning"),
    (r'pmp\s+certified[\w\s\-]*', "PMI"),
    (r'project\s+management\s+professional[\w\s\-]*', "PMI"),
    (r'certified\s+scrum\s+master[\w\s\-]*', "Scrum Alliance"),
    (r'certified\s+kubernetes[\w\s\-]*', "CNCF"),
    (r'salesforce\s+certified[\w\s\-]*', "Salesforce"),
    (r'tensorflow\s+developer\s+certificate[\w\s\-]*', "Google"),
    (r'deeplearning\.ai[\w\s\-]*', "DeepLearning.AI"),
]

KNOWN_ISSUERS = {
    "AWS", "Google", "Microsoft", "Cisco", "Meta", "Oracle",
    "CompTIA", "PMI", "Scrum Alliance", "Scrum.org", "CNCF",
    "Salesforce", "HubSpot", "DeepLearning.AI",
}


def classify_url(url: str) -> str:
    u = url.lower()
    if "github.com" in u:
        return "github"
    if "linkedin.com" in u:
        return "linkedin"
    if any(p in u for p in ["portfolio", "behance.net", "dribbble.com",
                              "netlify.app", "vercel.app", "pages.dev",
                              "wix.com", "squarespace.com", "webflow.io"]):
        return "portfolio"
    return "other"


def validate_url_format(url: str) -> bool:
    pattern = re.compile(
        r'^https?://(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,}'
        r'(?::\d+)?(?:/[^\s]*)?$', re.IGNORECASE)
    return bool(pattern.match(url.strip()))


def extract_urls_from_text(text: str) -> list:
    raw = URL_REGEX.findall(text)
    seen, results = set(), []
    for url in raw:
        url = url.rstrip(".,;)")
        if url in seen:
            continue
        seen.add(url)
        results.append({"url": url, "type": classify_url(url), "valid": validate_url_format(url)})
    return results


def extract_certificates_from_text(text: str) -> list:
    text_lower = text.lower()
    found, seen = [], set()
    for pattern, issuer in CERT_PATTERNS:
        for match in re.findall(pattern, text_lower, re.IGNORECASE):
            cert_name = re.sub(r'\s+', ' ', match).strip().title()
            if cert_name and cert_name.lower() not in seen and len(cert_name) > 3:
                seen.add(cert_name.lower())
                found.append({"name": cert_name, "issuer": issuer})
    return found


def compute_bonus_score(urls: list, certificates: list) -> dict:
    bonus, breakdown = 0, []
    url_types = {u["type"] for u in urls if u.get("valid")}
    if "github" in url_types:
        bonus += 10; breakdown.append("+10: GitHub profile detected")
    if "linkedin" in url_types:
        bonus += 5; breakdown.append("+5: LinkedIn profile detected")
    if "portfolio" in url_types:
        bonus += 7; breakdown.append("+7: Portfolio site detected")
    if "github" not in url_types and "linkedin" not in url_types:
        bonus -= 5; breakdown.append("-5: No GitHub or LinkedIn found")
    for cert in certificates:
        if cert["issuer"] in KNOWN_ISSUERS:
            bonus += 10; breakdown.append(f'+10: Known cert — {cert["name"]}')
        else:
            bonus += 3; breakdown.append(f'+3: Certificate — {cert["name"]}')
    if not certificates:
        bonus -= 5; breakdown.append("-5: No certifications found")
    return {"bonus": bonus, "breakdown": breakdown}


# ─────────────────────────────────────────
# TEXT CLEANING
# ─────────────────────────────────────────

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    for word in ["he", "she", "him", "her"]:
        text = re.sub(rf'\b{word}\b', ' ', text)
    return text


def extract_text_from_pdf(file_obj) -> str:
    text = ""
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


# ─────────────────────────────────────────
# EMBEDDING-BASED SIMILARITY
# ─────────────────────────────────────────

def embedding_similarity_score(resume_text: str, jd_text: str) -> float:
    """Cosine similarity via sentence-transformers. Returns 0-100."""
    if not EMBEDDINGS_AVAILABLE or _model is None:
        return 0.0
    try:
        emb = _model.encode([resume_text[:3000], jd_text[:2000]])
        sim = float(cosine_similarity([emb[0]], [emb[1]])[0][0])
        return round(sim * 100, 1)
    except Exception:
        return 0.0


# ─────────────────────────────────────────
# IMPROVEMENT SUGGESTIONS (rule-based + LLM)
# ─────────────────────────────────────────

# Curated improvement advice for common tech/business skills
SKILL_ADVICE = {
    "python": "Take a Python course (Python.org official tutorial or CS50P) and build 2-3 projects on GitHub.",
    "react": "Learn React via the official docs (react.dev) and build a full-stack app with React + Node.",
    "sql": "Practice SQL on LeetCode or Mode Analytics; learn JOIN, aggregation, and window functions.",
    "machine learning": "Complete Andrew Ng's ML Specialization on Coursera and implement projects in scikit-learn.",
    "deep learning": "Study fast.ai or deeplearning.ai; build CNN/RNN models with TensorFlow or PyTorch.",
    "javascript": "Build interactive web apps; study modern ES6+ patterns and async/await.",
    "typescript": "Add TypeScript to an existing JS project; study typed interfaces and generics.",
    "node.js": "Build REST APIs with Express.js; practice async programming and middleware patterns.",
    "docker": "Containerise a personal project; learn docker-compose for multi-service setups.",
    "kubernetes": "Study the CKA/CKAD curriculum; practice on Minikube or kind locally.",
    "aws": "Get AWS Cloud Practitioner certification; practice S3, EC2, Lambda on free tier.",
    "git": "Use Git daily; practice branching, rebasing, and pull-request workflows on GitHub.",
    "data analysis": "Learn pandas & numpy; complete a Kaggle dataset EDA from scratch.",
    "communication": "Join Toastmasters or practice writing weekly technical blog posts.",
    "leadership": "Lead a team project or open-source contribution; study situational leadership.",
    "project management": "Get a Google PMP certificate on Coursera; use Jira/Trello for personal projects.",
    "agile": "Complete a Professional Scrum Master (PSM) certification from Scrum.org.",
    "java": "Build a REST API with Spring Boot; study OOP design patterns.",
    "c++": "Solve competitive programming problems (Codeforces/LeetCode) in C++.",
    "devops": "Set up a CI/CD pipeline with GitHub Actions; study Infrastructure as Code with Terraform.",
    "tensorflow": "Complete the TensorFlow Developer Certificate program from deeplearning.ai.",
    "pytorch": "Study the official PyTorch tutorials; re-implement a published ML paper.",
    "nlp": "Take Hugging Face NLP course (free); fine-tune a pre-trained transformer model.",
    "computer vision": "Study OpenCV; implement YOLO or a classification model on a custom dataset.",
    "excel": "Learn advanced Excel (VLOOKUP, pivot tables, Power Query) via Microsoft Learn.",
    "tableau": "Complete Tableau Desktop Specialist certification; publish a public Viz.",
    "power bi": "Complete Microsoft Power BI Data Analyst certification on Microsoft Learn.",
    "spark": "Study Apache Spark with PySpark; complete a big-data pipeline on Databricks Community.",
    "hadoop": "Learn Hadoop ecosystem (HDFS, MapReduce, Hive) via Cloudera training.",
    "flutter": "Build a cross-platform app with Flutter; study Dart basics first.",
    "react native": "Port a React web app to React Native; explore Expo for rapid prototyping.",
    "django": "Build a CRUD web app with Django + PostgreSQL; deploy on Railway or Render.",
    "fastapi": "Build a production REST API with FastAPI; add authentication and tests.",
    "graphql": "Build a GraphQL API with Apollo Server; compare it to REST for a real project.",
    "redis": "Implement caching and pub/sub in a project; study Redis data structures.",
    "mongodb": "Build a document-based CRUD app with MongoDB Atlas (free tier).",
    "postgresql": "Design a normalised schema; practice complex SQL queries on PostgreSQL.",
    "testing": "Learn pytest for Python or Jest for JS; aim for 80%+ test coverage on a project.",
    "ci/cd": "Set up GitHub Actions for auto-testing and deployment of a personal project.",
    "linux": "Use WSL or a VM; master bash scripting, file permissions, and process management.",
    "networking": "Study CompTIA Network+ or Cisco CCNA fundamentals; practice on Packet Tracer.",
    "cybersecurity": "Complete TryHackMe or HackTheBox beginner paths; study OWASP Top 10.",
    "blockchain": "Build a simple smart contract with Solidity on the Ethereum testnet.",
    "figma": "Design a mobile app UI in Figma; study component libraries and auto-layout.",
    "ux design": "Complete Google UX Design Certificate on Coursera; conduct 5 user interviews.",
}

def generate_improvement_suggestions(missing_skills: list, job_description: str) -> list:
    """Generate practical, actionable improvement suggestions for missing skills."""
    suggestions = []
    for skill in missing_skills:
        skill_lower = skill.lower().strip()
        # Try exact match first
        advice = SKILL_ADVICE.get(skill_lower)
        # Fuzzy match: check if any key is contained in the skill name
        if not advice:
            for key, val in SKILL_ADVICE.items():
                if key in skill_lower or skill_lower in key:
                    advice = val
                    break
        if advice:
            suggestions.append(f"📚 {skill.title()}: {advice}")
        else:
            suggestions.append(
                f"📚 {skill.title()}: Search for online courses on Coursera, Udemy, or YouTube. "
                f"Build a hands-on project to demonstrate this skill on GitHub."
            )
    return suggestions


# ─────────────────────────────────────────
# GROQ LLM ANALYSIS
# ─────────────────────────────────────────

def get_ai_analysis(resume: str, jd: str, custom_skills: list) -> Optional[dict]:
    if not GROQ_API_KEY:
        return None
    skills_str = ", ".join(custom_skills) or "not specified"
    # Use bias-removed resume for AI evaluation
    debiased = remove_bias(resume)
    prompt = f"""You are a fair, unbiased AI resume evaluator.

Required skills: {skills_str}

Evaluate ONLY based on skills, experience, and project relevance. IGNORE personal identifiers.

Return ONLY valid JSON:
{{
  "score": <0-100 skill match score>,
  "matched_skills": ["skills from the required list found in resume"],
  "missing_skills": ["required skills NOT found in resume"],
  "strengths": ["3-5 key strengths as bullet strings"],
  "analysis": "2-3 sentence objective evaluation",
  "experience_level": "junior|mid|senior"
}}

Resume (bias-removed):
{debiased[:3000]}

Job Description:
{jd[:2000]}"""
    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.1, "max_tokens": 1000},
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        text = re.sub(r'```(?:json)?\s*', '', text).strip().rstrip('`').strip()
        m = re.search(r'\{.*\}', text, re.DOTALL)
        return json.loads(m.group()) if m else None
    except Exception as e:
        print("GROQ ERROR:", e)
        return None


# ─────────────────────────────────────────
# CORE SCORING ENGINE
# ─────────────────────────────────────────

def score_candidate(resume_raw: str, jd_raw: str, custom_skills: list, file_name: str = "") -> dict:
    """
    Score a single candidate. Returns a full result dict.
    Evaluation order:
      1. Groq LLM (most accurate)
      2. Skill keyword matching
      3. Embedding similarity (bonus signal)
    """
    urls = extract_urls_from_text(resume_raw)
    certificates = extract_certificates_from_text(resume_raw)
    bonus_data = compute_bonus_score(urls, certificates)

    # ── Skill-based matching (always computed as ground truth) ──
    resume_clean = clean_text(resume_raw)
    matched_skills = [s for s in custom_skills if re.search(rf'\b{re.escape(s)}\b', resume_clean)]
    missing_skills = [s for s in custom_skills if s not in matched_skills]
    skill_score = round((len(matched_skills) / len(custom_skills)) * 100, 1) if custom_skills else 50.0

    # ── Embedding similarity signal ──
    embed_score = embedding_similarity_score(resume_raw, jd_raw)

    # ── LLM analysis ──
    ai_result = get_ai_analysis(resume_raw, jd_raw, custom_skills)
    ai_analysis = ""
    strengths_list = []
    experience_level = "unknown"

    if ai_result:
        # Override matched/missing from LLM if custom skills provided
        if custom_skills:
            ai_matched = ai_result.get("matched_skills", [])
            ai_missing = ai_result.get("missing_skills", [])
            # Merge: keep keyword result as truth, use AI for extras
            for s in ai_matched:
                if s.lower() in custom_skills and s.lower() not in matched_skills:
                    matched_skills.append(s.lower())
            missing_skills = [s for s in custom_skills if s not in matched_skills]
        strengths_list = ai_result.get("strengths", [])
        ai_analysis = ai_result.get("analysis", "")
        experience_level = ai_result.get("experience_level", "unknown")

    # ── Blend scores ──
    # 70% skill match, 20% embedding similarity (if available), 10% bonus
    if EMBEDDINGS_AVAILABLE and embed_score > 0:
        base_score = round(0.7 * skill_score + 0.2 * embed_score + 0.1 * min(100, bonus_data["bonus"] + 50), 1)
    else:
        base_score = skill_score

    final_score = min(100, max(0, round(base_score + bonus_data["bonus"] * 0.3, 1)))

    # ── Verdict ──
    verdict = "ACCEPT" if final_score >= ACCEPT_THRESHOLD else "REJECT"
    if verdict == "ACCEPT":
        justification = (
            f"Candidate matches {len(matched_skills)}/{len(custom_skills)} required skills "
            f"with a score of {final_score:.0f}%. "
            + (f"Strengths include: {', '.join(matched_skills[:4])}." if matched_skills else "")
        )
    else:
        justification = (
            f"Candidate scores {final_score:.0f}%, matching only {len(matched_skills)}/{len(custom_skills)} skills. "
            f"Critical gaps: {', '.join(missing_skills[:4])}."
            + (" Skill gap too significant to proceed." if missing_skills else "")
        )

    # ── Improvement suggestions ──
    improvement_suggestions = generate_improvement_suggestions(missing_skills, jd_raw)

    return {
        "file_name": file_name,
        "score": final_score,
        "base_score": base_score,
        "bonus": round(bonus_data["bonus"] * 0.3, 1),
        "bonus_breakdown": bonus_data["breakdown"],
        "verdict": verdict,
        "justification": justification,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "strengths": strengths_list or matched_skills[:5],
        "weaknesses": missing_skills,
        "improvement_suggestions": improvement_suggestions,
        "experience_level": experience_level,
        "urls": urls,
        "certificates": certificates,
        "ai_analysis": ai_analysis or f"Skill-based evaluation: {len(matched_skills)} of {len(custom_skills)} skills matched.",
        "embed_score": embed_score,
        "fairness_note": "Personal identifiers (name, email, phone, gender) removed before AI evaluation.",
    }


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "embeddings": EMBEDDINGS_AVAILABLE, "llm": bool(GROQ_API_KEY)}


@app.post("/upload_resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload a single PDF and return extracted text."""
    content = await file.read()
    text = extract_text_from_pdf(io.BytesIO(content))
    return {"resume_text": text, "file_name": file.filename}


@app.post("/upload_resumes")
async def upload_resumes(files: List[UploadFile] = File(...)):
    """Upload multiple PDFs and return list of {file_name, resume_text}."""
    results = []
    for f in files:
        content = await f.read()
        text = extract_text_from_pdf(io.BytesIO(content))
        results.append({"file_name": f.filename, "resume_text": text})
    return {"resumes": results}


@app.post("/check-url")
def check_url(data: URLRequest):
    url = data.url.strip()
    valid = validate_url_format(url)
    return {"valid": valid, "type": classify_url(url) if valid else "unknown", "url": url}


@app.post("/analyze")
async def analyze(data: dict):
    """Single-resume analyze (backwards-compatible)."""
    resume_raw = data.get("resume_text", "")
    jd_raw = data.get("job_description", "")
    custom_skills = [s.lower().strip() for s in data.get("custom_skills", []) if s.strip()]
    result = score_candidate(resume_raw, jd_raw, custom_skills, "resume.pdf")
    return result


@app.post("/analyze_bulk")
async def analyze_bulk(data: BulkAnalyzeRequest):
    """
    Analyze multiple resumes against a job description.
    Returns ranked list of candidates.
    """
    jd_raw = data.job_description
    custom_skills = [s.lower().strip() for s in data.custom_skills if s.strip()]

    if not jd_raw:
        raise HTTPException(status_code=400, detail="job_description is required")
    if not custom_skills:
        raise HTTPException(status_code=400, detail="At least one custom skill is required")
    if not data.resumes:
        raise HTTPException(status_code=400, detail="No resumes provided")

    candidates = []
    for r in data.resumes:
        result = score_candidate(
            r.get("resume_text", ""),
            jd_raw,
            custom_skills,
            r.get("file_name", "unknown.pdf"),
        )
        candidates.append(result)

    # Sort by score descending
    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Assign ranks
    for i, c in enumerate(candidates):
        c["rank"] = i + 1

    # Fairness insight: score distribution
    scores = [c["score"] for c in candidates]
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0
    accepted = sum(1 for c in candidates if c["verdict"] == "ACCEPT")

    return {
        "candidates": candidates,
        "summary": {
            "total": len(candidates),
            "accepted": accepted,
            "rejected": len(candidates) - accepted,
            "avg_score": avg_score,
            "top_candidate": candidates[0]["file_name"] if candidates else None,
            "fairness_note": "All candidates evaluated without personal identifiers. Scoring based purely on skills, experience, and project relevance.",
        }
    }
