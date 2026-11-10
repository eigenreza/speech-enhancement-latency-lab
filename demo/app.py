"""Demo entry point: page navigation. Run with `streamlit run demo/app.py`."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

views = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(views / "start.py", title="Start here", default=True),
    st.Page(views / "listen.py", title="Listen"),
    st.Page(views / "quality_vs_cost.py", title="Quality versus cost"),
    st.Page(views / "hard_cases.py", title="Hard cases"),
    st.Page(views / "echo.py", title="Echo"),
]
st.navigation(pages).run()
