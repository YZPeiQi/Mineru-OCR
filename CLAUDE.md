# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a wrapper repository for using [MinerU](https://github.com/opendatalab/MinerU) (magic-pdf) to parse PDFs into structured Markdown/JSON. It is NOT the MinerU source code itself — it wraps the `mineru` CLI command.

## Running the OCR Pipeline

```bash
# Direct usage via Python
python minerU_ocr.py
```

The script processes `12345.pdf` and outputs results to `mineru_out/` and `output/all.md`.

### Key Functions (minerU_ocr.py)

- `run_mineru_ocr_english(pdf_path, out_dir, backend)` — runs MinerU with `-l en` for English OCR
- `run_mineru_ocr_no_lang(pdf_path, out_dir, backend)` — fallback if `-l` flag is unsupported
- `collect_markdowns(out_dir)` — collects all `.md` files from MinerU output
- `merge_markdowns(md_files, merged_md_path)` — merges multiple MD files into one, fixing image paths

## Architecture

The MinerU tool itself is a separate pip package (`magic-pdf` / `mineru`). This repository uses it as a subprocess:

```
PDF → mineru CLI (magic-pdf) → markdown/JSON files → merge into all.md
```

The `mineru_out/` directory contains per-PDF outputs with:
- `{name}_model.json` — document model output
- `{name}_middle.json` — middle processing data
- `{name}_content_list.json` — content list
- `{name}.md` — markdown
- `images/` — extracted images

## Dependencies

MinerU must be installed separately:
```bash
pip install magic-pdf
```

The `mineru` command must be available in PATH.
