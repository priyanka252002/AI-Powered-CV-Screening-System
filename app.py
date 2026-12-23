import json
import os
import re
import tempfile
import time

import pandas as pd
import requests
from flask import Flask, flash, redirect, render_template, request, send_file, url_for
from google import genai
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

COL_NAME = "Name"
COL_EMAIL = "Email"
COL_LINK = "Resume Path"
TOP_N = 20
GEMINI_MODEL = "gemini-3.5-flash-lite"
PAUSE_SECONDS = 4                  # pause between Gemini calls (free tier limits requests per minute)
RETRIEVAL_WEIGHT = 0.3             # final score = 30% retrieval + 70% Gemini
AI_WEIGHT = 0.7

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY")

# Load the embedding model once when the app starts (slow the first time)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")


def load_pages(path):
    """Read a PDF or DOCX file and return its pages as LangChain Documents."""
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    if path.lower().endswith(".docx"):
        return Docx2txtLoader(path).load()
    return []


def download_cv(url, folder, number):
    """Download one CV. Returns the saved file path, or None if it failed."""
    if not isinstance(url, str) or not url.strip():
        return None
    ext = ".docx" if url.lower().split("?")[0].endswith(".docx") else ".pdf"
    path = os.path.join(folder, f"cv_{number}{ext}")
    try:
        response = requests.get(url, timeout=30)
        if response.status_code != 200:
            return None
        with open(path, "wb") as f:
            f.write(response.content)
        return path
    except Exception:
        return None


def ask_gemini(client, jd_text, chunk_texts):
    """Send the JD and a candidate's best chunks to Gemini. Returns (score, reason)."""
    context = "\n\n".join(chunk_texts)
    prompt = f"""
You are an experienced technical recruiter. Using ONLY the resume excerpts below,
evaluate how well this candidate fits the job description. Do not use outside knowledge.

Job description:
{jd_text}

Resume excerpts:
{context}

Respond with ONLY a JSON object, no other text:
{{"score": <integer 0-100>, "justification": "<one or two sentences>"}}
"""
    response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    match = re.search(r"\{.*\}", response.text, flags=re.DOTALL)
    data = json.loads(match.group(0))
    return float(data["score"]), str(data["justification"]).strip()


def screen(excel_path, jd_path, workdir):
    df = pd.read_excel(excel_path)

    missing = [c for c in (COL_NAME, COL_EMAIL, COL_LINK) if c not in df.columns]
    if missing:
        raise ValueError(f"Excel is missing column(s): {missing}. Found: {list(df.columns)}")

    client = genai.Client()   # reads GEMINI_API_KEY automatically

    # 1. Read the job description
    jd_text = "\n".join(p.page_content for p in load_pages(jd_path)).strip()
    if not jd_text:
        raise ValueError("Could not read any text from the job description file.")

    # 2. Download and read every CV, tagging each page with its candidate
    documents = []
    readable = set()
    for idx, row in df.iterrows():
        path = download_cv(row[COL_LINK], workdir, idx)
        if path is None:
            continue
        try:
            pages = load_pages(path)
        except Exception:
            continue
        for page in pages:
            if page.page_content.strip():
                page.metadata["candidate_idx"] = int(idx)
                documents.append(page)
                readable.add(int(idx))

    if not documents:
        raise ValueError("No CV text could be read. Check the links in your Excel sheet.")

    # 3. Chunk, embed, and store in FAISS
    chunks = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100).split_documents(documents)
    store = FAISS.from_documents(chunks, embedding_model)

    # 4. Search with the JD (lower distance = closer match), keep each candidate's chunks
    results = store.similarity_search_with_score(jd_text, k=len(chunks))
    by_candidate = {}
    for doc, distance in results:
        by_candidate.setdefault(doc.metadata["candidate_idx"], []).append((distance, doc.page_content))

    # 5. Retrieval score = average distance of the 3 best chunks, scaled to 0-100
    rows = []
    for cid, items in by_candidate.items():
        best3 = sorted(items, key=lambda x: x[0])[:3]
        rows.append({
            "cid": cid,
            "Name": df.loc[cid, COL_NAME],
            "Email": df.loc[cid, COL_EMAIL],
            "avg_distance": sum(d for d, _ in best3) / len(best3),
            "best_chunks": [text for _, text in best3],
        })
    ranked = pd.DataFrame(rows)

    low, high = ranked["avg_distance"].min(), ranked["avg_distance"].max()
    if high == low:
        ranked["Retrieval Score"] = 100.0
    else:
        ranked["Retrieval Score"] = ((high - ranked["avg_distance"]) / (high - low) * 100).round(1)

    # 6. Shortlist the top candidates by retrieval, then let Gemini score only those
    shortlist = ranked.sort_values("Retrieval Score", ascending=False).head(TOP_N).copy()

    ai_scores, reasons = [], []
    for _, row in shortlist.iterrows():
        score, reason = None, None
        # Try up to 4 times: Gemini sometimes answers "503 high demand" for a moment
        for attempt in range(4):
            try:
                score, reason = ask_gemini(client, jd_text, row["best_chunks"])
                break
            except Exception as e:
                print(f"Gemini attempt {attempt + 1} failed for {row['Name']}: {e}")
                time.sleep(5 * (attempt + 1))   # wait 5s, 10s, 15s, 20s
        if score is None:
            # Still failing: keep going, and mark this candidate clearly
            ai_scores.append(float("nan"))
            reasons.append("AI scoring unavailable (Gemini error). Ranked by retrieval score only.")
        else:
            ai_scores.append(score)
            reasons.append(reason)
        print(f"Scored {row['Name']}")
        time.sleep(PAUSE_SECONDS)

    shortlist["AI Score"] = ai_scores
    shortlist["Justification"] = reasons
    blended = RETRIEVAL_WEIGHT * shortlist["Retrieval Score"] + AI_WEIGHT * shortlist["AI Score"]
    # If a candidate has no AI score, fall back to the retrieval score
    shortlist["Final Score"] = blended.fillna(shortlist["Retrieval Score"]).round(1)

    shortlist = shortlist.sort_values("Final Score", ascending=False).reset_index(drop=True)
    shortlist.insert(0, "Rank", range(1, len(shortlist) + 1))
    shortlist = shortlist[["Rank", "Name", "Email", "Final Score", "AI Score", "Retrieval Score", "Justification"]]

    # 7. Candidates whose CV could not be downloaded or read
    review = df[~df.index.isin(readable)][[COL_NAME, COL_EMAIL]]

    output_path = os.path.join(workdir, "top_candidates.xlsx")
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        shortlist.to_excel(writer, sheet_name=f"Top {TOP_N}", index=False)
        review.to_excel(writer, sheet_name="Needs Manual Review", index=False)
    return output_path


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/screen", methods=["POST"])
def run_screening():
    excel_file = request.files.get("excel")
    jd_file = request.files.get("jd")

    if not excel_file or not excel_file.filename.lower().endswith(".xlsx"):
        flash("Please upload the candidates Excel file (.xlsx).")
        return redirect(url_for("home"))
    if not jd_file or not jd_file.filename.lower().endswith((".pdf", ".docx")):
        flash("Please upload the job description as a PDF or DOCX.")
        return redirect(url_for("home"))
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        flash("Gemini API key is missing. Set the GEMINI_API_KEY environment variable and restart the app.")
        return redirect(url_for("home"))

    workdir = tempfile.mkdtemp()
    excel_path = os.path.join(workdir, "candidates.xlsx")
    jd_path = os.path.join(workdir, "jd" + os.path.splitext(jd_file.filename)[1].lower())
    excel_file.save(excel_path)
    jd_file.save(jd_path)

    try:
        output_path = screen(excel_path, jd_path, workdir)
    except Exception as e:
        flash(f"Something went wrong: {e}")
        return redirect(url_for("home"))

    return send_file(output_path, as_attachment=True, download_name="top_20_candidates.xlsx")


if __name__ == "__main__":
    app.run(debug=False)