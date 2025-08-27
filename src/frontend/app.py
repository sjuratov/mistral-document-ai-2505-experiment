import streamlit as st
import requests
from pathlib import Path
from io import BytesIO
from urllib.parse import quote
import time
import os

# Get backend URL from environment variable or use default
BACKEND_URL = os.getenv('BACKEND_URL', 'http://localhost:8000')

st.set_page_config(page_title='Documents Information Extraction')

st.title('Documents Information Extraction')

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

if user_id:
    r = requests.get(f"{BACKEND_URL}/list", params={'user_id': user_id})
    if r.status_code == 200:
        data = r.json()
        uploaded = data.get('uploaded', [])
        outputs = data.get('outputs', [])
        # Ensure we only show top-level files from the input and output folders
        # (filter out any nested paths like 'images/img-0.jpeg')
        def is_top_level(name: str) -> bool:
            return ('/' not in name) and ('\\' not in name)

        uploaded = [n for n in uploaded if is_top_level(n)]
        outputs = [n for n in outputs if is_top_level(n)]
        st.subheader('Uploaded')
        for fn in uploaded:
            # Link to preview endpoint for uploaded files
            preview_url = f"{BACKEND_URL}/preview/{user_id}/{quote(fn)}"
            st.markdown(f"- [{fn}]({preview_url})")
            # If it's an image, also show an inline preview
            if fn.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                pr = requests.get(f"{BACKEND_URL}/preview/{user_id}/{quote(fn)}")
                if pr.status_code == 200:
                    st.image(BytesIO(pr.content), caption=fn)

        # Trigger processing button moved here (after uploaded list, before outputs)
        if st.button('Trigger processing'):
            # Request backend to process files for this user
            proc_resp = requests.post(f"{BACKEND_URL}/process", data={'user_id': user_id})
            try:
                st.write(proc_resp.json())
            except Exception:
                st.write(proc_resp.text)

            # Poll the /list endpoint briefly to pick up newly created outputs
            refreshed = False
            with st.spinner('Waiting for processing to complete and refreshing outputs...'):
                for _ in range(10):  # poll for up to ~10 seconds
                    time.sleep(1)
                    lr = requests.get(f"{BACKEND_URL}/list", params={'user_id': user_id})
                    if lr.status_code == 200:
                        latest = lr.json()
                        latest_outputs = latest.get('outputs', [])
                        latest_uploaded = latest.get('uploaded', [])
                        # if outputs changed, update local variables and stop polling
                        if latest_outputs != outputs:
                            outputs = latest_outputs
                            uploaded = latest_uploaded
                            refreshed = True
                            break

            if refreshed:
                st.success('Outputs updated')
            else:
                st.info('Processing request sent; results may take longer. Refresh the page to check later.')

        # Outputs: render only pretty hyperlinks (URL-encode paths)
        st.subheader('Outputs')
        for out in outputs:
            dl = f"{BACKEND_URL}/download/file?user_id={user_id}&path={quote(out)}"
            st.markdown(f"- [{out}]({dl})")

    if st.button('Create ZIP file'):
        dl = requests.get(f"{BACKEND_URL}/download", params={'user_id': user_id})
        if dl.status_code == 200:
            st.download_button('Download ZIP file', dl.content, file_name=f'{user_id}_results.zip')
        else:
            st.write(dl.text)

