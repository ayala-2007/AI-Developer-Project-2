@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"

findstr /r /c:"^COHERE_API_KEY=[A-Za-z0-9]" .env >nul 2>&1
if errorlevel 1 (
  echo Paste your Cohere API key after COHERE_API_KEY= , save, close Notepad, then run again.
  notepad .env
  exit /b
)

where uv >nul 2>&1
if errorlevel 1 (
  echo uv is not installed. Trying with Python...
  if not exist .venv\Scripts\python.exe py -3 -m venv .venv >nul 2>&1
  if not exist .venv\Scripts\python.exe python -m venv .venv
  if not exist .venv\Scripts\python.exe goto nopython
  .venv\Scripts\python.exe -m pip install gradio llama-index-core llama-index-embeddings-cohere llama-index-llms-cohere llama-index-vector-stores-pinecone netfree-unstrict-ssl pinecone python-dotenv
) else (
  uv sync
)
if errorlevel 1 goto failed

.venv\Scripts\python.exe prepare.py
if errorlevel 1 goto failed
.venv\Scripts\python.exe agent.py
if errorlevel 1 goto failed
exit /b

:nopython
echo Python was not found. Install Python 3.11 or newer and run again.
pause
exit /b 1

:failed
echo.
echo Something failed. Copy the last lines above and send them, without the API key.
pause
