@echo off
cd /d "%~dp0python"
".venv\Scripts\python.exe" -m streamlit run app_streamlit.py --server.address 127.0.0.1 --server.port 8501
