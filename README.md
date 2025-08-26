## Table of contents

- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
- [What happens when you run the script](#what-happens-when-you-run-the-script)
- [Extending the project](#extending-the-project)
- [License](#license)


Small utility that sends PDFs and images to the Azure AI Foundry Mistral Document model (`mistral-document-ai-2505`) and writes simple Markdown outputs.

This repository contains:

- `process_document.py` — batch processor: scans `documents/input`, sends each PDF/image to the model, and writes Markdown outputs to `documents/output` with the same base filename and a `.md` extension.
- `requirements.txt` — Python dependencies.
- `.env` — store `AZURE_API_KEY` (already present in this repo). Do NOT commit secrets to source control.

Prerequisites
-------------

- Python 3.8+
- The `uv` library manager (optional, recommended) or a working Python environment
- An Azure AI Foundry endpoint that supports the `mistral-document-ai-2505` model, and an API key with access to it.

Quick start
-----------

1. Preferred: use the `uv` library manager to sync the project environment (recommended):

```bat
uv sync
```

If you don't use `uv`, you can install dependencies with pip:

```bat
pip install -r requirements.txt
```

2. Add credentials to `.env` in the repository root:

```properties
AZURE_API_KEY=your_api_key_here
# Optional: override the endpoint if different from the default used in the scripts
# AZURE_ENDPOINT=https://your-account.services.ai.azure.com/providers/mistral/azure/ocr
```

3. Add files to process into `documents/input/`. Supported file types:

- PDF: `.pdf`
- Images: `.jpg`, `.jpeg`, `.png`, `.gif`, `.tif`, `.tiff`, `.bmp`

4. Run the batch processor (processes all files found in `documents/input') using `uv`:

```bat
uv run process_document.py
```

If you don't use `uv`, you can still run with Python directly:

```bat
python process_document.py
```

5. Find Markdown outputs in `documents/output/`. Filenames match the input base name with `.md` extension.

What happens when you run the script
-----------------------------------

- The script scans `documents/input/` and sends each supported file (PDF or image) to the configured Mistral Document model for inference.
- For every processed input file the script creates two artifacts in `documents/output/`:
	- `<basename>.json` — the full raw JSON response returned by the model (complete output/schema).
	- `<basename>.md` — a human-friendly Markdown rendering built from the `pages[*].markdown` fields and image metadata.
- Any images returned inside `pages[*].images` are written to `documents/output/images/` using the filename taken from the image `id` property (for example `img-0.jpeg`). The renderer rewrites image links in the Markdown so they point to `images/<id>`.
- Image files are saved from the `image_base64` attribute (Pillow is used to convert/save as JPEG when possible; a raw-bytes fallback is used if Pillow can't process the data).
- The script prints progress and per-file errors to the console and continues processing remaining files if an error occurs for one input.





Extending the project
---------------------

- Add richer Markdown formatting and table extraction once you have a sample JSON response.
- Add concurrency (thread or process pool) to speed up large batches.
- Add retry/backoff for transient API errors.
- Add unit tests for the parser once the response schema is known.

License
-------

This sample is provided as-is for demonstration and educational purposes.

