import streamlit as st
import requests
from pathlib import Path
from io import BytesIO
import os

# Get backend URL from environment variable or use default
BACKEND_URL = os.getenv('BACKEND_URL', 'http://localhost:8000')


def new_session_id():
    # request backend with empty upload to get a session id; but simpler: call /list without id
    r = requests.get(f"{BACKEND_URL}/list", params={'session_id': ''})
    if r.status_code == 200:
        return r.json().get('session_id')
    return None


st.set_page_config(page_title='Document AI (multi-user prototype)')

st.title('Document AI - multi-user prototype')

st.sidebar.header('Session')
session_id = st.sidebar.text_input('Session ID (leave blank to create)', value='')
if not session_id:
    if 'session_id' not in st.session_state:
        st.session_state['session_id'] = ''
    if st.sidebar.button('Create new session') or not st.session_state['session_id']:
        # create by uploading no files (backend will generate id on upload), but we can generate client-side
        import uuid
        st.session_state['session_id'] = uuid.uuid4().hex
    session_id = st.session_state['session_id']
else:
    st.session_state['session_id'] = session_id

st.sidebar.write('Active session:')
st.sidebar.code(session_id)

st.header('Upload files')
uploaded_files = st.file_uploader('Choose one or more files', accept_multiple_files=True)
if uploaded_files:
    if st.button('Upload to backend'):
        files = []
        for f in uploaded_files:
            files.append(('files', (f.name, f.getvalue(), f.type)))
        resp = requests.post(f"{BACKEND_URL}/upload", params={'session_id': session_id}, files=files)
        st.write(resp.json())

st.header('Preview uploaded files')
if st.button('Refresh list'):
    pass

if session_id:
    r = requests.get(f"{BACKEND_URL}/list", params={'session_id': session_id})
    if r.status_code == 200:
        data = r.json()
        uploaded = data.get('uploaded', [])
        outputs = data.get('outputs', [])
        st.subheader('Uploaded')
        for fn in uploaded:
            st.write(fn)
            if fn.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                pr = requests.get(f"{BACKEND_URL}/preview/{session_id}/{fn}")
                if pr.status_code == 200:
                    st.image(BytesIO(pr.content), caption=fn)
        st.subheader('Outputs')
        for out in outputs:
            st.write(out)
            dl = f"{BACKEND_URL}/download/file?session_id={session_id}&path={out}"
            st.markdown(f"[Download {out}]({dl})")

    if st.button('Trigger processing'):
        r = requests.post(f"{BACKEND_URL}/process", params={'session_id': session_id})
        st.write(r.json())

    if st.button('Download all results (zip)'):
        dl = requests.get(f"{BACKEND_URL}/download", params={'session_id': session_id})
        if dl.status_code == 200:
            st.download_button('Download ZIP', dl.content, file_name=f'{session_id}_results.zip')
        else:
            st.write(dl.text)

