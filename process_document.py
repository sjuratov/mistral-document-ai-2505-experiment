import os
import base64
import io
import json
import requests
from dotenv import load_dotenv
from PIL import Image
import re
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.console import Console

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

    # Save raw JSON response (previously we wrote JSON into .md files — keep raw as .json)
    base = os.path.splitext(os.path.basename(file_path))[0]
    os.makedirs(output_dir, exist_ok=True)
    out_json_path = os.path.join(output_dir, base + '.json')
    with open(out_json_path, 'w', encoding='utf-8') as f:
        json.dump(response, f, indent=2, ensure_ascii=False)
    print(f"Saved raw JSON to {out_json_path}")

    # Render human-friendly markdown output alongside the raw JSON
    try:
        rendered = render_markdown_from_response(response, base, output_dir)
        out_md_path = os.path.join(output_dir, base + '.md')
        with open(out_md_path, 'w', encoding='utf-8') as f:
            f.write(rendered)
        print(f"Wrote rendered Markdown to {out_md_path}")
    except Exception as e:
        print(f"Failed to render markdown for {file_path}: {e}")

    return True


def process_all(input_dir='documents/input', output_dir='documents/output'):
    if not os.path.isdir(input_dir):
        print(f"Input directory does not exist: {input_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in sorted(os.listdir(input_dir)) if os.path.isfile(os.path.join(input_dir, f))]
    processed = 0
    console = Console()
    with Progress(
        SpinnerColumn(),
        TextColumn("{task.fields[filename]}", justify="left"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("processing", total=len(files), filename="")
        for fn in files:
            progress.update(task, filename=f"Processing {processed + 1}/{len(files)}: {fn}")
            fp = os.path.join(input_dir, fn)
            ok = process_file(fp, output_dir)
            if ok:
                processed += 1
            progress.advance(task)
    console.log(f"Processed {processed} file(s) from {input_dir} -> {output_dir}")

    # After generating outputs, try to fix existing markdown image links to point to ./images/<file>
    try:
        fix_md_image_links(output_dir)
    except Exception as e:
        print(f"Failed to fix markdown image links: {e}")


def render_markdown_from_response(response_json, base_name, output_dir):
    """Render human-readable Markdown from the model response using the provided schema.

    Strategy:
    - Iterate pages by their `index`.
    - For each page, take the `markdown` field as the textual content (keeps tables intact).
    - Place images by vertical position: sort images by `top_left_y` and insert them into
      the markdown content at an approximate position derived from the image Y / page height.
    - If `image_base64` is present, write the image to `documents/output/images/` and embed it.
    """
    pages = response_json.get('pages', [])
    lines = []
    lines.append(f"# {base_name}")
    lines.append("")
    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)

    # ensure pages sorted by index
    pages_sorted = sorted(pages, key=lambda p: int(p.get('index', 0)))
    for p in pages_sorted:
        idx = p.get('index', 0)
        lines.append(f"## Page {idx + 1}")
        lines.append("")
        page_markdown = p.get('markdown', '') or ''
        images = p.get('images', []) or []

        # Save images using the filename provided in images[].id and rewrite markdown links
        for im in images:
            img_id = im.get('id')
            if not img_id:
                continue
            safe_name = os.path.basename(img_id)
            # ensure extension
            name_root, name_ext = os.path.splitext(safe_name)
            if not name_ext:
                name_ext = '.jpg'
                safe_name = safe_name + name_ext

            b64 = im.get('image_base64')
            if b64:
                try:
                    # strip data URI prefix if present and normalize
                    if isinstance(b64, str) and b64.startswith('data:'):
                        try:
                            b64 = b64.split(',', 1)[1]
                        except Exception:
                            pass
                    if isinstance(b64, str):
                        b64_clean = ''.join(b64.split())
                    else:
                        b64_clean = b64
                    img_bytes = base64.b64decode(b64_clean)
                    out_path_img = os.path.join(images_dir, safe_name)
                    # try Pillow first
                    try:
                        with Image.open(io.BytesIO(img_bytes)) as pil_img:
                            fmt = 'JPEG' if name_ext.lower() in ('.jpg', '.jpeg') else 'PNG'
                            to_save = pil_img.convert('RGB') if fmt == 'JPEG' else pil_img
                            to_save.save(out_path_img, format=fmt, quality=90 if fmt == 'JPEG' else None)
                            print(f"Saved image: {out_path_img}")
                    except Exception as pil_err:
                        # fallback: write raw bytes
                        try:
                            with open(out_path_img, 'wb') as outf:
                                outf.write(img_bytes)
                            print(f"Saved raw image bytes to: {out_path_img} (Pillow error: {pil_err})")
                        except Exception as write_err:
                            print(f"Failed to save image {safe_name}: {write_err}")
                except Exception as e:
                    print(f"Error decoding/saving image {img_id}: {e}")

            # rewrite markdown image links that reference this id to point into images/
            esc = re.escape(os.path.basename(img_id))
            pattern = re.compile(r'(!\[[^\]]*\]\()(?:\./)?' + esc + r'(\))')
            page_markdown = pattern.sub(r'\1images/' + safe_name + r'\2', page_markdown)

        # append the (updated) markdown for the page
        lines.append(page_markdown)
        lines.append('\n---\n')
        # end page

    return '\n'.join(lines)


def fix_md_image_links(output_dir):
    """Scan .md files in output_dir and rewrite image links to point to files in ./images/.

    Heuristics:
    - For each image link in a Markdown file, if the target path does not start with 'images/', try
      to find an image filename in output_dir/images/ that contains the link basename (without ext).
    - Replace the link target with 'images/<found-filename>'.
    """
    images_dir = os.path.join(output_dir, 'images')
    if not os.path.isdir(images_dir):
        return
    image_files = os.listdir(images_dir)
    md_pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
    for fn in os.listdir(output_dir):
        if not fn.lower().endswith('.md'):
            continue
        path = os.path.join(output_dir, fn)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        except Exception:
            continue

        changed = False
        def replace_link(match):
            alt, target = match.group(1), match.group(2)
            # if already points to images/, leave
            if target.startswith('images/') or target.startswith('./images/'):
                return match.group(0)
            # extract basename without extension
            base = os.path.splitext(os.path.basename(target))[0]
            # try to find image file containing the base
            for img in image_files:
                if base in os.path.splitext(img)[0]:
                    new_target = f'images/{img}'
                    nonlocal_changed()
                    return f'![{alt}]({new_target})'
            # no match, return original
            return match.group(0)

        # helper to set changed flag from inner function
        changed_flag = {'v': False}
        def nonlocal_changed():
            changed_flag['v'] = True

        new_text = md_pattern.sub(replace_link, text)
        if changed_flag['v']:
            try:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(new_text)
                print(f"Updated image links in {path}")
            except Exception as e:
                print(f"Failed to write updated md {path}: {e}")


if __name__ == '__main__':
    # Default behavior: process all files in documents/input
    process_all()
