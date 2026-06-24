#!/usr/bin/env python3
"""Pipeline orchestrator — recursive directory processing with batch Ollama refinement."""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

from ocr_donut import extract_structure, load_model as load_donut
from ocr_vision import extract_text as vision_extract
from review_ollama import refine_batch, finalize_chapter

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
TMP_DIR_NAME = ".tmp"


def _find_chapter_dirs(root: Path) -> list[Path]:
    """Find directories containing images, recursively."""
    chapters = []
    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        if path.name == TMP_DIR_NAME:
            continue
        has_images = any(
            f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            for f in path.iterdir()
        )
        if has_images:
            chapters.append(path)
    return chapters


def extract_page(image_path: Path, tmp_dir: Path) -> dict | None:
    stem = image_path.stem
    logger.info("━━━ %s ━━━", image_path.name)

    donut_result = None
    try:
        donut_result = extract_structure(image_path)
        donut_file = tmp_dir / f"{stem}_donut.json"
        donut_file.write_text(
            json.dumps(donut_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("[Donut] OK (confidence=%.4f)", donut_result["confidence"])
    except Exception as e:
        logger.warning("[Donut] FALHOU: %s", e)

    ocr_result = vision_extract(image_path)
    ocr_file = tmp_dir / f"{stem}_ocr.txt"
    ocr_file.write_text(ocr_result["text"], encoding="utf-8")
    logger.info("[OCR  ] OK (confidence=%.4f, lines=%d)",
                ocr_result["confidence"], ocr_result["line_count"])

    has_donut = donut_result is not None and donut_result.get("blocks")
    has_ocr = ocr_result.get("text", "").strip()

    if not has_donut and not has_ocr:
        logger.warning("[SKIP] %s — sem conteúdo", image_path.name)
        return None

    return {"image": str(image_path), "donut": donut_result, "ocr": ocr_result}


def process_chapter(chapter_dir: Path, output_dir: Path, tmp_dir: Path, model: str) -> dict:
    images = sorted(
        p for p in chapter_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    chapter_name = chapter_dir.name
    chapter_tmp = tmp_dir / chapter_name
    chapter_tmp.mkdir(parents=True, exist_ok=True)

    logger.info("Capítulo: %s (%d imagens)", chapter_name, len(images))

    # Stage 1+2: extract all pages
    pages = []
    errors = []

    for i, image in enumerate(images, 1):
        logger.info("── [%d/%d] ──", i, len(images))
        try:
            page = extract_page(image, chapter_tmp)
            if page is not None:
                pages.append(page)
        except Exception as e:
            logger.error("[ERRO] %s: %s", image.name, e)
            errors.append({"image": str(image), "error": str(e)})

    if not pages:
        logger.warning("[SKIP] Capítulo %s — nenhuma página com conteúdo", chapter_name)
        return {"chapter": chapter_name, "skipped": True, "errors": errors}

    # Stage 3: batch Ollama refinement (chunks of 5 pages)
    logger.info("━━━ LLM: refinando %d páginas em chunks ━━━", len(pages))
    llm_result = refine_batch(pages, model=model)

    # Stage 4: final pass — unify full chapter
    logger.info("━━━ LLM: passe final — unificando capítulo ━━━")
    final_markdown = finalize_chapter(llm_result["markdown"], model=model)

    output_file = output_dir / f"{chapter_name}.md"
    output_file.write_text(final_markdown + "\n", encoding="utf-8")
    logger.info("[OK ] %s", output_file.name)

    return {
        "chapter": chapter_name,
        "total_images": len(images),
        "pages_extracted": len(pages),
        "errors": errors,
        "output": str(output_file),
        "confidence": llm_result["confidence"],
    }


def run_pipeline(input_dir: Path, output_dir: Path, model: str):
    chapters = _find_chapter_dirs(input_dir)

    if not chapters:
        # Single directory with images (no subdirectories)
        chapters = [input_dir]

    output_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = output_dir / TMP_DIR_NAME
    tmp_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Pipeline iniciado: %d capítulos", len(chapters))
    logger.info("Input:  %s", input_dir)
    logger.info("Output: %s", output_dir)
    logger.info("Modelo: %s", model)

    load_donut()

    results = []
    for ci, chapter in enumerate(chapters, 1):
        logger.info("╔══════════════════════════════════════╗")
        logger.info("║ Capítulo %d/%d: %s", ci, len(chapters), chapter.name)
        logger.info("╚══════════════════════════════════════╝")
        result = process_chapter(chapter, output_dir, tmp_dir, model)
        results.append(result)

    # Cleanup tmp
    logger.info("Limpando arquivos temporários...")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Summary
    summary = {
        "input": str(input_dir),
        "output": str(output_dir),
        "model": model,
        "chapters": results,
    }

    summary_file = output_dir / "pipeline_summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = sum(1 for r in results if not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    total_errors = sum(len(r.get("errors", [])) for r in results)

    logger.info("━━━ RESUMO GERAL ━━━")
    logger.info("Capítulos: %d | OK: %d | Pulados: %d | Erros: %d",
                len(results), ok, skipped, total_errors)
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
    parser.add_argument("-i", "--input", required=True,
                        help="Diretório raiz (com subpastas por capítulo)")
    parser.add_argument("-o", "--output", required=True, help="Diretório base de saída")
    parser.add_argument("-m", "--model", default="qwen3:8b", help="Modelo Ollama")
    args = parser.parse_args()

    input_dir = Path(args.input).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Não é um diretório: {input_dir}")

    output_dir = Path(args.output).resolve() / input_dir.name
    run_pipeline(input_dir, output_dir, args.model)


if __name__ == "__main__":
    main()
