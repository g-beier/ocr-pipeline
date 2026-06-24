#!/usr/bin/env python3
"""Pipeline orchestrator — pipelined extraction + Ollama refinement with live dashboard."""

import argparse
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path

from ocr_donut import extract_structure, load_model as load_donut
from ocr_vision import extract_text as vision_extract
from review_ollama import refine_batch, finalize_chapter

OLLAMA_URL = "http://localhost:11434"

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
TMP_DIR_NAME = ".tmp"

# ANSI
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
BLUE = "\033[34m"
RED = "\033[31m"
CLEAR_LINE = "\033[2K"
SAVE_CUR = "\033[s"
REST_CUR = "\033[u"
HIDE_CUR = "\033[?25l"
SHOW_CUR = "\033[?25h"


class Dashboard:
    STATUS_LINES = 4

    def __init__(self, total_chapters: int):
        self.total_chapters = total_chapters
        self.lock = threading.Lock()
        self.extract_status = f"{DIM}idle{RESET}"
        self.refine_status = f"{DIM}idle{RESET}"
        self.chapter_done = 0
        self.start_time = time.monotonic()
        self._active = True

        cols = os.get_terminal_size(fallback=(80, 24)).columns
        self.width = min(cols, 100)

        sys.stdout.write("\n" * self.STATUS_LINES)
        sys.stdout.flush()

    def _elapsed(self) -> str:
        s = int(time.monotonic() - self.start_time)
        m, s = divmod(s, 60)
        h, m = divmod(m, 60)
        if h:
            return f"{h}h{m:02d}m{s:02d}s"
        return f"{m:02d}m{s:02d}s"

    def _render(self):
        bar = "━" * self.width
        progress = f"{self.chapter_done}/{self.total_chapters}"
        elapsed = self._elapsed()

        lines = [
            f"{DIM}{bar}{RESET}",
            f"  {CYAN}▶ EXTRACT{RESET}  {self.extract_status}",
            f"  {BLUE}▶ REFINE {RESET}  {self.refine_status}",
            f"{DIM}{bar}  {progress} capítulos  {elapsed}{RESET}",
        ]

        # Move up, clear, write, stay at bottom
        sys.stdout.write(f"\033[{self.STATUS_LINES}A")
        for line in lines:
            sys.stdout.write(f"{CLEAR_LINE}{line}\n")
        sys.stdout.flush()

    def refresh(self):
        with self.lock:
            if self._active:
                self._render()

    def set_extract(self, status: str):
        with self.lock:
            self.extract_status = status
            if self._active:
                self._render()

    def set_refine(self, status: str):
        with self.lock:
            self.refine_status = status
            if self._active:
                self._render()

    def chapter_complete(self):
        with self.lock:
            self.chapter_done += 1
            if self._active:
                self._render()

    def log(self, msg: str):
        with self.lock:
            sys.stdout.write(f"\033[{self.STATUS_LINES}A")
            sys.stdout.write(f"{CLEAR_LINE}{msg}\n")
            # Re-push status lines down
            sys.stdout.write(f"\033[{self.STATUS_LINES - 1}B")
            if self._active:
                self._render()

    def close(self):
        with self.lock:
            self._active = False
            sys.stdout.write(f"\033[{self.STATUS_LINES}A")
            for _ in range(self.STATUS_LINES):
                sys.stdout.write(f"{CLEAR_LINE}\n")
            sys.stdout.write(f"\033[{self.STATUS_LINES}A")
            sys.stdout.flush()


def _check_ollama(model: str):
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError):
        raise SystemExit(f"{RED}✗ Ollama não está rodando em {OLLAMA_URL}{RESET}")

    available = [m["name"] for m in data.get("models", [])]
    normalized = model if ":" in model else f"{model}:latest"
    if normalized not in available:
        names = ", ".join(available) or "(nenhum)"
        raise SystemExit(
            f"{RED}✗ Modelo '{model}' não encontrado no Ollama.{RESET}\n"
            f"  Disponíveis: {names}\n"
            f"  Baixe com: ollama pull {model}"
        )


def _find_chapter_dirs(root: Path) -> list[Path]:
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


def extract_page(image_path: Path, tmp_dir: Path, dash: Dashboard) -> dict | None:
    stem = image_path.stem

    donut_result = None
    try:
        donut_result = extract_structure(image_path)
        donut_file = tmp_dir / f"{stem}_donut.json"
        donut_file.write_text(
            json.dumps(donut_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        dash.log(f"  {YELLOW}⚠ Donut falhou: {image_path.name}: {e}{RESET}")

    ocr_result = vision_extract(image_path)
    ocr_file = tmp_dir / f"{stem}_ocr.txt"
    ocr_file.write_text(ocr_result["text"], encoding="utf-8")

    has_donut = donut_result is not None and donut_result.get("blocks")
    has_ocr = ocr_result.get("text", "").strip()

    if not has_donut and not has_ocr:
        return None

    return {"image": str(image_path), "donut": donut_result, "ocr": ocr_result}


def extract_chapter(chapter_dir: Path, tmp_dir: Path, dash: Dashboard) -> tuple[str, list[dict], list[dict]]:
    images = sorted(
        p for p in chapter_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    chapter_name = chapter_dir.name
    chapter_tmp = tmp_dir / chapter_name
    chapter_tmp.mkdir(parents=True, exist_ok=True)

    pages = []
    errors = []

    for i, image in enumerate(images, 1):
        dash.set_extract(f"{BOLD}{chapter_name}{RESET} {DIM}{image.name}{RESET}  [{i}/{len(images)}]")
        try:
            page = extract_page(image, chapter_tmp, dash)
            if page is not None:
                pages.append(page)
        except Exception as e:
            dash.log(f"  {RED}✗ {image.name}: {e}{RESET}")
            errors.append({"image": str(image), "error": str(e)})

    dash.set_extract(f"{GREEN}✓ {chapter_name}{RESET} {DIM}({len(pages)} páginas){RESET}")
    return chapter_name, pages, errors


def refine_chapter(chapter_name: str, pages: list[dict], output_dir: Path, model: str, dash: Dashboard) -> dict:
    if not pages:
        dash.log(f"  {YELLOW}⚠ {chapter_name}: sem conteúdo, pulando{RESET}")
        return {"chapter": chapter_name, "skipped": True}

    n_chunks = (len(pages) + 4) // 5
    dash.set_refine(f"{BOLD}{chapter_name}{RESET}  {DIM}refinando {len(pages)} páginas em {n_chunks} chunks{RESET}")
    llm_result = refine_batch(pages, model=model)

    dash.set_refine(f"{BOLD}{chapter_name}{RESET}  {DIM}passe final — unificando{RESET}")
    final_markdown = finalize_chapter(llm_result["markdown"], model=model)

    output_file = output_dir / f"{chapter_name}.md"
    output_file.write_text(final_markdown + "\n", encoding="utf-8")

    dash.log(f"  {GREEN}✓ {chapter_name}.md{RESET}")
    dash.set_refine(f"{GREEN}✓ {chapter_name}{RESET}")
    dash.chapter_complete()

    return {
        "chapter": chapter_name,
        "pages_extracted": len(pages),
        "output": str(output_file),
        "confidence": llm_result["confidence"],
    }


def run_pipeline(input_dir: Path, output_dir: Path, model: str):
    chapters = _find_chapter_dirs(input_dir)

    if not chapters:
        chapters = [input_dir]

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / TMP_DIR_NAME
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _check_ollama(model)

    print(f"\n{BOLD}Pipeline: Donut + Vision OCR + Ollama → Markdown{RESET}")
    print(f"{DIM}Input:  {input_dir}{RESET}")
    print(f"{DIM}Output: {output_dir}{RESET}")
    print(f"{DIM}Modelo: {model}{RESET}")
    print(f"{DIM}Capítulos: {len(chapters)}{RESET}\n")

    # Silence noisy loggers
    import logging
    for name in ("transformers", "httpx", "urllib3", "httpcore", "ocr_donut", "ocr_vision", "review_ollama"):
        logging.getLogger(name).setLevel(logging.WARNING)

    print(f"{DIM}Carregando Donut...{RESET}")
    load_donut()
    print(f"{GREEN}✓ Donut carregado{RESET}\n")

    sys.stdout.write(HIDE_CUR)
    dash = Dashboard(len(chapters))

    results = []
    all_errors = []

    try:
        with ThreadPoolExecutor(max_workers=1) as extractor:
            pending_extraction: Future | None = None

            if chapters:
                pending_extraction = extractor.submit(extract_chapter, chapters[0], tmp_dir, dash)

            for ci in range(len(chapters)):
                chapter = chapters[ci]

                chapter_name, pages, errors = pending_extraction.result()
                all_errors.extend(errors)

                if ci + 1 < len(chapters):
                    next_chapter = chapters[ci + 1]
                    pending_extraction = extractor.submit(extract_chapter, next_chapter, tmp_dir, dash)
                else:
                    dash.set_extract(f"{DIM}concluído{RESET}")

                result = refine_chapter(chapter_name, pages, output_dir, model, dash)
                result["errors"] = errors
                result["total_images"] = sum(
                    1 for p in chapter.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                )
                results.append(result)

    finally:
        dash.close()
        sys.stdout.write(SHOW_CUR)

    shutil.rmtree(tmp_dir, ignore_errors=True)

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

    elapsed = dash._elapsed()
    print(f"\n{BOLD}━━━ RESUMO ━━━{RESET}")
    print(f"  Capítulos: {ok} OK  {skipped} pulados  {total_errors} erros")
    print(f"  Tempo: {elapsed}")
    print(f"  Saída: {output_dir}\n")

    return summary


def main():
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
