import streamlit as st
import requests
from pathlib import Path
from io import BytesIO
import os

# Get backend URL from environment variable or use default
BACKEND_URL = os.getenv('BACKEND_URL', 'http://localhost:8000')

st.set_page_config(page_title='Document AI (multi-user prototype)')

st.title('Document AI - multi-user prototype')

st.sidebar.header('User Login')

# Initialize session state for logged in user
if 'logged_in_user' not in st.session_state:
    st.session_state.logged_in_user = 'default'

# Display current logged in user
st.sidebar.markdown("**Currently logged in as:**")
st.sidebar.markdown(f"🔐 **{st.session_state.logged_in_user}**")
st.sidebar.markdown("---")

# Login as different user section
st.sidebar.markdown("**Login as different user:**")
new_user_input = st.sidebar.text_input('Enter username:', placeholder='e.g., john_doe, admin, user123')

if st.sidebar.button('Login'):
    if new_user_input.strip():
        st.session_state.logged_in_user = new_user_input.strip()
        st.sidebar.success(f"Logged in as: {st.session_state.logged_in_user}")
        st.rerun()
    else:
        st.sidebar.error("Please enter a username")

# Use the logged in user for all API calls
user_id = st.session_state.logged_in_user

st.header('Upload files')
uploaded_files = st.file_uploader('Choose one or more files', accept_multiple_files=True)
if uploaded_files:
    if st.button('Upload to backend'):
        files = []
        for f in uploaded_files:
            files.append(('files', (f.name, f.getvalue(), f.type)))
        resp = requests.post(f"{BACKEND_URL}/upload", data={'user_id': user_id}, files=files)
        st.write(resp.json())

st.header('Preview uploaded files')
if st.button('Refresh list'):
    pass

if user_id:
    r = requests.get(f"{BACKEND_URL}/list", params={'user_id': user_id})
    if r.status_code == 200:
        data = r.json()
        uploaded = data.get('uploaded', [])
        outputs = data.get('outputs', [])
        st.subheader('Uploaded')
        for fn in uploaded:
            st.write(fn)
            if fn.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                pr = requests.get(f"{BACKEND_URL}/preview/{user_id}/{fn}")
                if pr.status_code == 200:
                    st.image(BytesIO(pr.content), caption=fn)
        st.subheader('Outputs')
        for out in outputs:
            st.write(out)
            dl = f"{BACKEND_URL}/download/file?user_id={user_id}&path={out}"
            st.markdown(f"[Download {out}]({dl})")

    if st.button('Trigger processing'):
        r = requests.post(f"{BACKEND_URL}/process", data={'user_id': user_id})
        st.write(r.json())

    if st.button('Download all results (zip)'):
        dl = requests.get(f"{BACKEND_URL}/download", params={'user_id': user_id})
        if dl.status_code == 200:
            st.download_button('Download ZIP', dl.content, file_name=f'{user_id}_results.zip')
        else:
            st.write(dl.text)

