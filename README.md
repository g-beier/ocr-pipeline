# pdf-tools-python

Pipeline de Document Understanding para converter imagens de publicações dos Escoteiros do Brasil em Markdown estruturado.

## Arquitetura

Pipeline de 4 estágios com processamento paralelo:

1. **Donut** (`scripts/ocr_donut.py`) — extração de estrutura semântica (títulos, seções, listas) via modelo `naver-clova-ix/donut-base-finetuned-docvqa`
2. **Apple Vision OCR** (`scripts/ocr_vision.py`) — extração de texto bruto com alta fidelidade
3. **Ollama LLM — Refinamento** (`scripts/review_ollama.py`) — reconciliação Donut + OCR em Markdown, processando 5 páginas por chunk
4. **Ollama LLM — Unificação** — passe final no capítulo completo para corrigir junções entre chunks, hierarquia de headings e duplicatas

O orquestrador (`scripts/pipeline.py`) executa extração e refinamento em paralelo: enquanto o Ollama refina o capítulo N, Donut + OCR já extraem o capítulo N+1.

## Requisitos

- Python 3.11+
- macOS (Apple Vision Framework)
- [Ollama](https://ollama.ai) rodando localmente com modelo (padrão: `qwen3:8b`)
- Modelo Donut em cache local do HuggingFace

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Baixar modelo Donut (uma vez)
python -c "from transformers import DonutProcessor, VisionEncoderDecoderModel; DonutProcessor.from_pretrained('naver-clova-ix/donut-base-finetuned-docvqa'); VisionEncoderDecoderModel.from_pretrained('naver-clova-ix/donut-base-finetuned-docvqa')"

# Baixar modelo Ollama (uma vez)
ollama pull qwen3:8b
```

## Uso

```bash
python scripts/pipeline.py -i input/manual_escoteiro -o output/ [-m qwen3:8b] [--clean]
```

### Estrutura de entrada

```
input/manual_escoteiro/
  00_abertura/
    arquivo-001.jpg
    arquivo-002.jpg
    ...
  01_capitulo/
    ...
  99_creditos/
    ...
```

Cada subdiretório é tratado como um capítulo. O pipeline navega recursivamente e gera um `.md` por capítulo.

### Estrutura de saída

```
output/manual_escoteiro/
  00_abertura.md
  01_capitulo.md
  99_creditos.md
  pipeline_summary.json
```

### Módulos individuais

```bash
# Donut (imagens → JSON)
python scripts/ocr_donut.py input/capitulo output/

# Vision OCR (imagens → texto)
python scripts/ocr_vision.py input/capitulo output/

# Ollama refiner (JSON + texto → Markdown)
python scripts/review_ollama.py output/donut.json output/ocr.txt -o output/final.md
```

## Dashboard

Durante a execução, um dashboard no terminal mostra em tempo real:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ▶ EXTRACT  03_capitulo  arquivo-007.jpg  [7/12]
  ▶ REFINE   02_capitulo  refinando 11 páginas em 3 chunks
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  2/15 capítulos  04m32s
```

## Características

- Processamento paralelo (extração + refinamento em pipeline)
- Refinamento chunked (5 páginas por chamada LLM) + passe final de unificação
- Fallback automático para OCR-only quando Donut falha
- Filtragem de prompt leak do Donut
- Modelo Donut carregado do cache local (sem requisições HTTP)
- Confidence scoring em cada estágio
- Determinístico (`temperature=0`, `do_sample=False`, `think=false`)
- Retomável — capítulos já processados (`.md` existente) são pulados; extração cacheada em `.tmp/` permite retomar após interrupção
- `--clean` reprocessa do zero e limpa `.tmp/` de cada capítulo ao terminar
