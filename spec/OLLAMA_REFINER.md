# Ollama Markdown Refiner

## Responsabilidade

Unificar:

- estrutura do Donut
- texto do OCR

e gerar Markdown final limpo.

## Entrada

```json
{
  "donut": {...},
  "ocr": "..."
}
```

## Regras

- Nunca inventar conteúdo
- Priorizar estrutura do Donut
- Usar OCR para correção textual
- Corrigir quebras de linha
- Normalizar Markdown:
  - títulos (#)
  - subtítulos (##)
  - listas (-)

## Prompt do LLM (Ollama)

```text
You are a document reconstruction engine.

You receive:
1. Structured document layout (Donut JSON)
2. Raw OCR text

Task:
- Merge both sources
- Produce clean Markdown
- Preserve hierarchy
- Fix OCR errors using context
- Do NOT hallucinate missing content

Output: Markdown only.
```
