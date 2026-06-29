import streamlit as st
import requests

st.title("Cloud Removal for LISS-IV")
u = st.file_uploader("Upload cloudy image")

if u and st.button("Run"):
    files = {"image": (u.name, u.getvalue(), u.type)}
    r = requests.post("http://localhost:8000/predict", files=files)
    if r.status_code == 200:
        st.success("Done")
        st.image(r.content)
