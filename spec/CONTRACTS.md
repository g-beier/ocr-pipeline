# Contratos de Dados

## Input padrão

```json
{
  "image_path": "string",
  "document_id": "string"
}
```

## Saída Donnut

```json
{
  "pages": [
    {
      "blocks": [
        {
          "type": "title | paragraph | list | table",
          "text": "string",
          "confidence": 0.0
        }
      ]
    }
  ]
}
```

## Saída OCR (Vision API)

```json
{
  "text": "string raw OCR",
  "confidence": 0.0
}
```

## Saída final (Markdown)

```markdown
# Title

## Section

- item
- item
```

---

# 📁 3. MÓDULO DONUT

## `spec/donut_module.md`

```markdown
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
```
