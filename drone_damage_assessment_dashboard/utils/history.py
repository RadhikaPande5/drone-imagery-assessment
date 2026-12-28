import streamlit as st
from datetime import datetime

def add_record(filename, dimensions, summary):
    records = st.session_state.setdefault("assessment_history", [])
    records.insert(0, {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Filename": filename,
        "Dimensions": f"{dimensions[0]} × {dimensions[1]}",
        "Predicted classes": len(summary)
    })

def get_history():
    return st.session_state.get("assessment_history", [])
