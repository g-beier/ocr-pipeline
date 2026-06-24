#!/usr/bin/env python3
"""Apple Vision OCR — extração de texto bruto com confidence scoring."""

import argparse
import logging
from pathlib import Path

import Vision
from Cocoa import NSURL

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def extract_text(image_path: Path) -> dict:
    url = NSURL.fileURLWithPath_(str(image_path))

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(True)

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
    success, error = handler.performRequests_error_([request], None)

    if not success:
        raise RuntimeError(error)

    lines = []
    confidences = []

    for observation in request.results():
        candidates = observation.topCandidates_(1)
        if candidates:
            candidate = candidates[0]
            lines.append(candidate.string())
            confidences.append(candidate.confidence())

    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return {
        "source": "vision_ocr",
        "image": str(image_path),
        "text": "\n".join(lines),
        "confidence": round(avg_confidence, 4),
        "line_count": len(lines),
    }


def process_image(image_path: Path, output_path: Path) -> dict:
    logger.info("[OCR] %s", image_path.name)

    result = extract_text(image_path)
    output_path.write_text(result["text"].strip() + "\n", encoding="utf-8")

    logger.info("[OK ] %s confidence=%.4f", output_path.name, result["confidence"])
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="OCR com Apple Vision → texto")
    parser.add_argument("input", help="Diretório de imagens")
    parser.add_argument("output", help="Diretório de saída")
    args = parser.parse_args()

    input_dir = Path(args.input).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Não é um diretório: {input_dir}")

    output_dir = Path(args.output).resolve() / input_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        print("Nenhuma imagem encontrada.")
        return

    print(f"Imagens: {len(images)}")
    print(f"Saída: {output_dir}")

    for image in images:
        try:
            output_file = output_dir / f"{image.stem}.md"
            process_image(image, output_file)
        except Exception as e:
            logger.error("[ERRO] %s: %s", image.name, e)

    print("Concluído.")


if __name__ == "__main__":
    main()
