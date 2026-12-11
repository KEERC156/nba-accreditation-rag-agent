Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m streamlit run web_app.py
exit $LASTEXITCODE
