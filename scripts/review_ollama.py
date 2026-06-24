#!/usr/bin/env python3
"""Ollama LLM refiner — merge Donut structure + OCR text into clean Markdown."""

import argparse
import json
import logging
from pathlib import Path
import urllib.request
import urllib.error

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1:8b"

SYSTEM_PROMPT = """You are a document reconstruction engine.

You receive:
1. Structured document layout (Donut JSON)
2. Raw OCR text

Task:
- Merge both sources into clean Markdown
- Use the Donut structure for hierarchy (titles, sections, lists)
- Use the OCR text for accurate content (fix OCR errors using context)
- Preserve the original document hierarchy
- Fix broken line breaks and word splits from OCR
- Normalize Markdown: titles (#), subtitles (##), lists (-)
- Do NOT hallucinate or invent missing content
- Do NOT add explanations or commentary

Output: Markdown only."""


def call_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 4096,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "")
    except urllib.error.URLError as e:
        raise ConnectionError(f"Ollama não disponível: {e}") from e


def refine(donut_result: dict, ocr_result: dict, model: str = DEFAULT_MODEL) -> dict:
    donut_json = json.dumps(donut_result.get("blocks", []), ensure_ascii=False, indent=2)
    ocr_text = ocr_result.get("text", "")

    prompt = f"""## Donut Structure (JSON)

```json
{donut_json}
```

## OCR Text (raw)

```
{ocr_text}
```

Merge the above sources into clean, well-structured Markdown."""

    logger.info("[LLM] Refinando com %s...", model)
    markdown = call_ollama(prompt, model=model)

    donut_conf = donut_result.get("confidence", 0.0)
    ocr_conf = ocr_result.get("confidence", 0.0)
    combined_confidence = round((donut_conf + ocr_conf) / 2, 4)

    result = {
        "source": "ollama_refiner",
        "model": model,
        "markdown": markdown.strip(),
        "confidence": {
            "donut": donut_conf,
            "ocr": ocr_conf,
            "combined": combined_confidence,
        },
    }

    logger.info("[LLM] OK. confidence_combined=%.4f", combined_confidence)
    return result


def refine_ocr_only(ocr_result: dict, model: str = DEFAULT_MODEL) -> dict:
    """Fallback: refine using only OCR text when Donut fails."""
    ocr_text = ocr_result.get("text", "")

    prompt = f"""## OCR Text (raw)

```
{ocr_text}
```

Convert the above OCR text into clean, well-structured Markdown.
Fix OCR errors, normalize formatting, and preserve document hierarchy."""

    logger.info("[LLM] Refinando (OCR-only fallback) com %s...", model)
    markdown = call_ollama(prompt, model=model)

    ocr_conf = ocr_result.get("confidence", 0.0)

    return {
        "source": "ollama_refiner",
        "model": model,
        "fallback": True,
        "markdown": markdown.strip(),
        "confidence": {
            "donut": 0.0,
            "ocr": ocr_conf,
            "combined": round(ocr_conf * 0.8, 4),
        },
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Ollama LLM refiner")
    parser.add_argument("donut_json", help="Arquivo JSON do Donut")
    parser.add_argument("ocr_text", help="Arquivo de texto OCR")
    parser.add_argument("-o", "--output", required=True, help="Arquivo Markdown de saída")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Modelo Ollama")
    args = parser.parse_args()

    donut_result = json.loads(Path(args.donut_json).read_text(encoding="utf-8"))
    ocr_result = {
        "text": Path(args.ocr_text).read_text(encoding="utf-8"),
        "confidence": 1.0,
    }

    result = refine(donut_result, ocr_result, model=args.model)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result["markdown"] + "\n", encoding="utf-8")

    print(f"[OK] {output_path}")


if __name__ == "__main__":
    main()
