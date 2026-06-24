You are a senior Python engineer.

Build a production-ready document processing pipeline with 3 stages:

1. Donut (HuggingFace Transformers)
2. Apple Vision OCR API (or stub if not available)
3. Ollama LLM (local API)

## Requirements

- Python 3.11+
- Modular architecture
- Each stage in separate file inside /scripts:
  - orc_donut.py
  - ocr_vision.py
  - ollama_refiner.py
  - pipeline.py

## Input

Folder of images:
input/dir/\*.jpg

## Output

Markdown files:
output/dir/\*.md

## Constraints

- No hallucination in LLM stage
- Must merge Donut + OCR outputs
- Must be deterministic (temperature = 0)
- Must support batch processing
- Must log each step

## Output format

Clean Markdown only.

## Bonus

- Add confidence scoring per stage
- Add fallback if Donut fails
