# pdf-tools-python

Pipeline de Document Understanding para converter imagens de publicações dos Escoteiros do Brasil em Markdown estruturado.

## Arquitetura

Pipeline de 3 estágios:

1. **Donut** (`scripts/ocr_donut.py`) — extração de estrutura semântica (títulos, seções, listas) via modelo `naver-clova-ix/donut-base-finetuned-docvqa`
2. **Apple Vision OCR** (`scripts/ocr_vision.py`) — extração de texto bruto com alta fidelidade
3. **Ollama LLM** (`scripts/review_ollama.py`) — reconciliação Donut + OCR em Markdown limpo, com `temperature=0`

Orquestrador: `scripts/pipeline.py`

## Requisitos

- Python 3.11+
- macOS (Apple Vision Framework)
- [Ollama](https://ollama.ai) rodando localmente com modelo (padrão: `llama3.1:8b`)

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

### Pipeline completo

```bash
python scripts/pipeline.py -i input/manual_escoteiro -o output/ -m llama3.1:8b
```

### Módulos individuais

```bash
# Donut (estrutura → JSON)
python scripts/ocr_donut.py input/manual_escoteiro output/

# Vision OCR (texto → Markdown)
python scripts/ocr_vision.py input/manual_escoteiro output/

# Ollama refiner (JSON + texto → Markdown)
python scripts/review_ollama.py output/donut.json output/ocr.txt -o output/final.md
```

## Estrutura

```
input/           # Pastas de imagens (JPG, PNG, TIFF)
output/          # Markdown gerado
scripts/         # Módulos do pipeline
  ocr_donut.py   # Estágio 1: Donut (estrutura)
  ocr_vision.py  # Estágio 2: Vision OCR (texto)
  review_ollama.py # Estágio 3: Ollama LLM (refinamento)
  pipeline.py    # Orquestrador
spec/            # Especificações e contratos
```

## Características

- Confidence scoring em cada estágio
- Fallback automático para OCR-only se Donut falhar
- Batch processing de diretórios
- Logging detalhado por etapa
- Metadados salvos em `.tmp/` para auditoria
- Determinístico (`temperature=0`, `do_sample=False`)
