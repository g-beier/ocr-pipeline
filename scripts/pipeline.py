#!/usr/bin/env python3
"""Pipeline orchestrator — Donut + Vision OCR + Ollama LLM refinement."""

import argparse
import json
import logging
import sys
from pathlib import Path

from ocr_donut import extract_structure, load_model as load_donut
from ocr_vision import extract_text as vision_extract
from review_ollama import refine, refine_ocr_only

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def process_image(image_path: Path, output_dir: Path, model: str, tmp_dir: Path) -> dict:
    stem = image_path.stem
    logger.info("━━━ %s ━━━", image_path.name)

    # Stage 1: Donut
    donut_result = None
    try:
        donut_result = extract_structure(image_path)
        donut_file = tmp_dir / f"{stem}_donut.json"
        donut_file.write_text(
            json.dumps(donut_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("[1/3] Donut OK (confidence=%.4f)", donut_result["confidence"])
    except Exception as e:
        logger.warning("[1/3] Donut FALHOU: %s — usando fallback OCR-only", e)

    # Stage 2: Vision OCR
    ocr_result = vision_extract(image_path)
    ocr_file = tmp_dir / f"{stem}_ocr.txt"
    ocr_file.write_text(ocr_result["text"], encoding="utf-8")
    logger.info("[2/3] Vision OCR OK (confidence=%.4f, lines=%d)",
                ocr_result["confidence"], ocr_result["line_count"])

    # Stage 3: Ollama LLM
    if donut_result is not None:
        llm_result = refine(donut_result, ocr_result, model=model)
    else:
        llm_result = refine_ocr_only(ocr_result, model=model)

    logger.info("[3/3] LLM OK (confidence=%s)", llm_result["confidence"])

    # Save final Markdown
    output_file = output_dir / f"{stem}.md"
    output_file.write_text(llm_result["markdown"] + "\n", encoding="utf-8")
    logger.info("[OK ] %s", output_file.name)

    # Save metadata
    meta = {
        "image": str(image_path),
        "output": str(output_file),
        "donut_confidence": donut_result["confidence"] if donut_result else None,
        "ocr_confidence": ocr_result["confidence"],
        "combined_confidence": llm_result["confidence"],
        "fallback": llm_result.get("fallback", False),
        "model": model,
    }
    meta_file = tmp_dir / f"{stem}_meta.json"
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return meta


def run_pipeline(input_dir: Path, output_dir: Path, model: str):
    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        logger.error("Nenhuma imagem encontrada em %s", input_dir)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = output_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Pipeline iniciado: %d imagens", len(images))
    logger.info("Input:  %s", input_dir)
    logger.info("Output: %s", output_dir)
    logger.info("Modelo: %s", model)

    load_donut()

    results = []
    errors = []

    for i, image in enumerate(images, 1):
        logger.info("── [%d/%d] ──", i, len(images))
        try:
            meta = process_image(image, output_dir, model, tmp_dir)
            results.append(meta)
        except Exception as e:
            logger.error("[ERRO] %s: %s", image.name, e)
            errors.append({"image": str(image), "error": str(e)})

    # Summary
    logger.info("━━━ RESUMO ━━━")
    logger.info("Processadas: %d/%d", len(results), len(images))
    if errors:
        logger.warning("Erros: %d", len(errors))
        for err in errors:
            logger.warning("  %s: %s", Path(err["image"]).name, err["error"])

    summary = {"total": len(images), "ok": len(results), "errors": errors, "results": results}
    summary_file = output_dir / ".tmp" / "pipeline_summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Concluído.")
    return summary


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Pipeline: Donut + Vision OCR + Ollama → Markdown"
    )
    parser.add_argument("-i", "--input", required=True, help="Diretório de imagens")
    parser.add_argument("-o", "--output", required=True, help="Diretório base de saída")
    parser.add_argument("-m", "--model", default="llama3.1:8b", help="Modelo Ollama")
    args = parser.parse_args()

    input_dir = Path(args.input).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Não é um diretório: {input_dir}")

    output_dir = Path(args.output).resolve() / input_dir.name
    run_pipeline(input_dir, output_dir, args.model)


if __name__ == "__main__":
    main()
