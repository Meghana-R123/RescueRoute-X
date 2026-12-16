"""Streamlit application entry point for RescueRoute-X."""

import streamlit as st

from dashboard.home import render_homepage
from src.config import DEFAULT_CONFIG


def main() -> None:
    """Configure Streamlit page settings and render the homepage."""
    st.set_page_config(
        page_title=f"{DEFAULT_CONFIG.project_name} | Ambulance Dispatch Research",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_homepage(DEFAULT_CONFIG)


if __name__ == "__main__":
    main()
