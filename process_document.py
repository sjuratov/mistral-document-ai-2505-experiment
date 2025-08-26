import os
import base64
import json
import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv('AZURE_API_KEY')
ENDPOINT = "https://new-ai-foundry-account.services.ai.azure.com/providers/mistral/azure/ocr"
MODEL = "mistral-document-ai-2505"

# Supported extensions and their MIME types
IMAGE_MIME = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.gif': 'image/gif',
    '.tif': 'image/tiff',
    '.tiff': 'image/tiff',
    '.bmp': 'image/bmp'
}


def encode_file_to_base64(file_path):
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def make_data_url(file_path):
    """Return (doc_type, data_url) where doc_type is 'document_url' or 'image_url'.
    Returns (None, None) for unsupported files.
    """
    _, ext = os.path.splitext(file_path.lower())
    if ext == '.pdf':
        b64 = encode_file_to_base64(file_path)
        return 'document_url', f"data:application/pdf;base64,{b64}"
    if ext in IMAGE_MIME:
        mime = IMAGE_MIME[ext]
        b64 = encode_file_to_base64(file_path)
        return 'image_url', f"data:{mime};base64,{b64}"
    return None, None


def call_mistral_api(doc_type, data_url):
    payload = {
        "model": MODEL,
        "document": {
            "type": doc_type,
            # field name differs for images vs documents in the curl examples
            ("document_url" if doc_type == 'document_url' else "image_url"): data_url
        },
        "include_image_base64": True
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    resp = requests.post(ENDPOINT, json=payload, headers=headers)
    resp.raise_for_status()
    return resp.json()


def response_to_markdown(response_json, source_filename):
    """Convert model JSON response to a reasonable Markdown representation.
    If the model returns clear text fields, include them; otherwise pretty-print JSON.
    """
    md_lines = [f"# OCR output for {source_filename}", ""]

    # Try common keys first
    if isinstance(response_json, dict):
        # flatten potential text blocks
        text_candidates = []
        # Common patterns: 'text', 'content', 'pages' with text blocks
        if 'text' in response_json and isinstance(response_json['text'], str):
            text_candidates.append(response_json['text'])
        if 'content' in response_json and isinstance(response_json['content'], str):
            text_candidates.append(response_json['content'])
        if 'pages' in response_json and isinstance(response_json['pages'], list):
            for p in response_json['pages']:
                if isinstance(p, dict):
                    # gather common keys inside page
                    for k in ('text', 'content'):
                        if k in p and isinstance(p[k], str):
                            text_candidates.append(p[k])
                    # sometimes lines/paragraphs are lists
                    if 'lines' in p and isinstance(p['lines'], list):
                        for ln in p['lines']:
                            if isinstance(ln, str):
                                text_candidates.append(ln)
                            elif isinstance(ln, dict) and 'text' in ln:
                                text_candidates.append(ln.get('text', ''))

        if text_candidates:
            md_lines.append('---')
            for t in text_candidates:
                md_lines.append(t)
                md_lines.append("")
            return '\n'.join(md_lines)

    # fallback: pretty JSON in a fenced code block
    md_lines.append('---')
    md_lines.append('```json')
    md_lines.append(json.dumps(response_json, indent=2, ensure_ascii=False))
    md_lines.append('```')
    return '\n'.join(md_lines)


def process_file(file_path, output_dir):
    doc_type, data_url = make_data_url(file_path)
    if doc_type is None:
        print(f"Skipping unsupported file type: {file_path}")
        return False
    try:
        response = call_mistral_api(doc_type, data_url)
    except Exception as e:
        print(f"Error calling API for {file_path}: {e}")
        return False

    md = response_to_markdown(response, os.path.basename(file_path))
    base = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(output_dir, base + '.md')
    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"Wrote {out_path}")
    return True


def process_all(input_dir='documents/input', output_dir='documents/output'):
    if not os.path.isdir(input_dir):
        print(f"Input directory does not exist: {input_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(os.listdir(input_dir))
    processed = 0
    for fn in files:
        fp = os.path.join(input_dir, fn)
        if os.path.isfile(fp):
            ok = process_file(fp, output_dir)
            if ok:
                processed += 1
    print(f"Processed {processed} file(s) from {input_dir} -> {output_dir}")


if __name__ == '__main__':
    # Default behavior: process all files in documents/input
    process_all()
