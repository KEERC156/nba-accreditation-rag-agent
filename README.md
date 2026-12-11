# NBA Accreditation & OBE Assistant

An assistant for NBA accreditation and outcome-based education (OBE), built
with Python, Streamlit, and IBM watsonx.ai. It uses
`ibm/granite-4-h-small` for language tasks and
`ibm/slate-125m-english-rtrvr-v2` for semantic retrieval over accreditation
PDFs.

## Features

- **Hybrid RAG Q&A:** Search indexed PDFs with keyword and semantic retrieval,
  then answer from retrieved excerpts with `[source, Page X]` citations.
- **Auto CO–PO/PSO Matrix & Red-Flag Auditor:** Generate outcome mappings,
  review assessor flags, and download the matrix as CSV or Markdown.
- **Criterion Readiness & Evidence Gap Auditor:** Assess listed department
  records against accreditation evidence, identify gaps, and download an
  audit report.

## Setup

From the project root, create a virtual environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `.env` from the example and set your IBM watsonx.ai credentials:

```powershell
Copy-Item .env.example .env
```

Set `WATSONX_API_KEY` and `WATSONX_PROJECT_ID` in `.env`. The optional
`WATSONX_URL` defaults to `https://us-south.ml.cloud.ibm.com`. Put the
accreditation PDFs to index in the `data` directory.

## Run the web app

```powershell
.\.venv\Scripts\python.exe -m streamlit run web_app.py
```

Alternatively, run `.\run.ps1` from PowerShell.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_app
```
