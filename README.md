# AI-Powered CV Screening System

## Project Overview
The AI-Powered CV Screening System is a Python-based application that automates the initial resume screening process. It compares candidate resumes against a given job description and ranks candidates based on their relevance and skills.

The system uses semantic search and Generative AI to evaluate resumes and generate candidate scores with explanations.

## Key Features
- Upload candidate details through an Excel file.
- Upload a job description in PDF or DOCX format.
- Extract text from candidate resumes in PDF and DOCX formats.
- Use FAISS for semantic similarity search.
- Use Google Gemini API for AI-based candidate evaluation.
- Calculate combined candidate scores.
- Rank and shortlist the top 20 candidates.
- Export screening results to an Excel file.
- Identify resumes requiring manual review.

## Technologies Used
- Python
- Flask
- Google Gemini API
- LangChain
- FAISS Vector Database
- Hugging Face Sentence Transformers
- Pandas
- PyPDF
- DOCX2TXT
- OpenPyXL
- HTML and CSS

## Project Workflow
1. Upload the candidate Excel file and job description.
2. Extract text from the job description and candidate resumes.
3. Generate embeddings using Hugging Face Sentence Transformers.
4. Retrieve relevant resume sections using FAISS.
5. Evaluate shortlisted candidates using Google Gemini.
6. Calculate final scores using retrieval and AI evaluation scores.
7. Rank candidates and generate an Excel report containing the top 20 candidates.

## Scoring Method
- Semantic Retrieval Score: 30%
- Gemini AI Evaluation Score: 70%

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/priyanka252002/AI-Powered-CV-Screening-System.git
cd AI-Powered-CV-Screening-System
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the environment

Windows:
```bash
venv\Scripts\activate
```

### 4. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

Add your credentials:
```env
GEMINI_API_KEY=your_gemini_api_key
FLASK_SECRET_KEY=your_random_secret_key
```

Never upload your actual `.env` file or API keys to GitHub.

### 6. Run the application
```bash
python app.py
```

Open your browser and visit:
`http://127.0.0.1:5000`

## Input Requirements
- Candidate Excel file containing the columns: `Name`, `Email`, and `Resume Path`.
- Job description in PDF or DOCX format.
- Resume links must be accessible for downloading.

## Output
The application generates an Excel report containing the top 20 ranked candidates, their scores, and AI-generated evaluation explanations. Resumes that could not be processed are listed for manual review.

## Note
This project is intended to support initial candidate screening. AI-generated scores should be reviewed by a human recruiter and should not be used as the sole basis for hiring decisions.

## Author
Priyanka Singh