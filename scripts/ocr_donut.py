#!/usr/bin/env python3
"""Donut model for document structure extraction."""

import argparse
import json
import logging
from pathlib import Path

import torch
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

logger = logging.getLogger(__name__)

MODEL_ID = "naver-clova-ix/donut-base-finetuned-docvqa"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}

STRUCTURE_PROMPT = "<s_docvqa><s_question>Extract document structure from the image. Return hierarchical JSON with titles, sections, lists and paragraphs.</s_question><s_answer>"

_model = None
_processor = None


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model():
    global _model, _processor
    if _model is not None:
        return _model, _processor

    device = _get_device()
    logger.info("Carregando Donut em %s...", device)

    _processor = DonutProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    _model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID, local_files_only=True)
    _model.to(device)
    _model.eval()

    logger.info("Donut carregado.")
    return _model, _processor


def extract_structure(image_path: Path) -> dict:
    model, processor = load_model()
    device = next(model.parameters()).device

    image = Image.open(image_path).convert("RGB")

    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

    decoder_input_ids = processor.tokenizer(
        STRUCTURE_PROMPT, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=model.config.decoder.max_position_embeddings,
            num_beams=1,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )

    sequence = outputs.sequences[0]
    raw_text = processor.tokenizer.decode(sequence, skip_special_tokens=False)

    scores = outputs.scores
    if scores:
        token_probs = [torch.softmax(s, dim=-1).max().item() for s in scores]
        confidence = sum(token_probs) / len(token_probs)
    else:
        confidence = 0.0

    parsed = processor.token2json(raw_text)

    result = {
        "source": "donut",
        "image": str(image_path),
        "confidence": round(confidence, 4),
        "blocks": _normalize_blocks(parsed),
        "raw": raw_text,
    }

    logger.info("[Donut] %s confidence=%.4f", image_path.name, confidence)
    return result


FILTERED_BLOCK_TYPES = {"question"}

def _normalize_blocks(parsed: dict) -> list[dict]:
    blocks = []
    if isinstance(parsed, dict):
        for key, value in parsed.items():
            if key in FILTERED_BLOCK_TYPES:
                continue
            if isinstance(value, list):
                for item in value:
                    blocks.append({"type": key, "text": str(item)})
            else:
                blocks.append({"type": key, "text": str(value)})
    elif isinstance(parsed, str):
        blocks.append({"type": "paragraph", "text": parsed})
    return blocks


def process_image(image_path: Path, output_path: Path):
    logger.info("[Donut] %s", image_path.name)
    result = extract_structure(image_path)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("[OK  ] %s", output_path.name)
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Donut — extração de estrutura de documento")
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
    load_model()

    for image in images:
        try:
            output_file = output_dir / f"{image.stem}.json"
            process_image(image, output_file)
        except Exception as e:
            logger.error("[ERRO] %s: %s", image.name, e)


if __name__ == "__main__":
    main()
