# Donut Module

## Responsabilidade

Extrair estrutura do documento a partir da imagem.

## Requisitos técnicos

- Usar HuggingFace Transformers
- Modelo base: naver-clova-ix/donut-base-finetuned-docvqa
- Executar em CPU ou MPS (Apple Silicon)

## Output esperado

JSON estruturado com blocos semânticos.

## Regras

- Não usar OCR externo
- Não fazer pós-processamento textual
- Apenas inferência estrutural

```text
Extract document structure from the image.
Return hierarchical JSON with titles, sections, lists and paragraphs.
Do not include explanations.
```
