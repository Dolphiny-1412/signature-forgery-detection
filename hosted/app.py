"""Entry point for free Streamlit Cloud hosting. Runs the main app from the repo root."""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
runpy.run_path(os.path.join(ROOT, "streamlit_app.py"), run_name="__main__")
