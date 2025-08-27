import os
import sys
import shutil
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import aiofiles
from fastapi.concurrency import run_in_threadpool

# Ensure repo root is on path so we can import the existing process_document.py without changing it
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import process_document  # noqa: E402

app = FastAPI(title="Document AI - Backend")

# Allow CORS from local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STORAGE_ROOT = Path(__file__).parent / 'documents'
STORAGE_ROOT.mkdir(exist_ok=True)


def get_user_dirs(user_id: str):
    base = STORAGE_ROOT / user_id
    input_dir = base / 'input'
    output_dir = base / 'output'
    images_dir = output_dir / 'images'
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    return base, input_dir, output_dir


@app.post('/upload')
async def upload_files(user_id: str = Form("default"), files: List[UploadFile] = File(...)):
    """Upload one or more files for a user. Uses 'default' user if not specified."""
    _, input_dir, _ = get_user_dirs(user_id)

    saved = []
    for uf in files:
        # Handle potential filename conflicts by adding timestamp and random suffix
        original_filename = uf.filename
        filename_stem = Path(original_filename).stem
        filename_suffix = Path(original_filename).suffix
        
        # Create a unique filename to avoid conflicts in multi-user scenarios
        counter = 1
        dest = input_dir / original_filename
        
        # If file already exists, generate a unique name
        while dest.exists():
            unique_filename = f"{filename_stem}_{counter}{filename_suffix}"
            dest = input_dir / unique_filename
            counter += 1
        
        # Save file
        async with aiofiles.open(dest, 'wb') as out_f:
            content = await uf.read()
            await out_f.write(content)
        saved.append(dest.name)

    return JSONResponse({'user_id': user_id, 'uploaded': saved})


@app.get('/list')
def list_uploaded(user_id: str = "default"):
    base, input_dir, output_dir = get_user_dirs(user_id)
    files = []
    for p in sorted(input_dir.iterdir()):
        if p.is_file():
            files.append(p.name)
    outputs = []
    for p in sorted(output_dir.iterdir()):
        if p.is_file():
            outputs.append(p.name)
    return {'user_id': user_id, 'uploaded': files, 'outputs': outputs}


@app.get('/preview/{user_id}/{filename}')
def preview_file(user_id: str, filename: str):
    _, input_dir, _ = get_user_dirs(user_id)
    path = input_dir / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail='File not found')
    # Let FileResponse pick content-type
    return FileResponse(path)


@app.post('/process')
async def process_user_files(user_id: str = Form("default")):
    """Process all files found in the user's input directory using the existing process_document.py logic."""
    _, input_dir, output_dir = get_user_dirs(user_id)
    files = [p for p in sorted(input_dir.iterdir()) if p.is_file()]
    if not files:
        return {'processed': 0, 'message': 'No files to process'}

    processed = 0
    errors = []

    # Run processing in threadpool because the existing module is blocking
    for p in files:
        try:
            ok = await run_in_threadpool(process_document.process_file, str(p), str(output_dir))
            if ok:
                processed += 1
        except Exception as e:
            errors.append({'file': p.name, 'error': str(e)})

    # Attempt to fix markdown image links (module function)
    try:
        await run_in_threadpool(process_document.fix_md_image_links, str(output_dir))
    except Exception:
        pass

    return {'processed': processed, 'errors': errors}


@app.get('/results')
def list_results(user_id: str = "default"):
    _, _, output_dir = get_user_dirs(user_id)
    results = []
    if output_dir.exists():
        for p in sorted(output_dir.rglob('*')):
            if p.is_file():
                # show relative path under output
                rel = p.relative_to(output_dir)
                results.append(str(rel).replace('\\', '/'))
    return {'user_id': user_id, 'results': results}


@app.get('/download')
def download_results(user_id: str = "default"):
    base, _, output_dir = get_user_dirs(user_id)
    if not output_dir.exists():
        raise HTTPException(status_code=404, detail='No results for user')

    # create a zip archive of the output directory inside the user's folder
    archive_name = base / f'{user_id}_results'
    # remove previous archives in the user's folder if present
    for ext in ('.zip', '.tar', '.gztar'):
        p = base / (archive_name.name + ext)
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    shutil.make_archive(str(archive_name), 'zip', root_dir=str(output_dir))
    zip_path = Path(str(archive_name) + '.zip')
    if not zip_path.exists():
        raise HTTPException(status_code=500, detail='Failed to create archive')
    return FileResponse(zip_path, media_type='application/zip', filename=f'{user_id}_results.zip')


@app.get('/download/file')
def download_file(user_id: str = "default", path: str = ""):
    # path is relative path under output dir
    _, _, output_dir = get_user_dirs(user_id)
    target = output_dir / Path(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail='File not found')
    return FileResponse(target, filename=target.name)
