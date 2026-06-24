# Pipeline de Document Understanding

## Objetivo

Converter imagens de documentos em Markdown estruturado de alta qualidade.

## Pipeline

### 1. Donut (estrutura semântica)

- Entrada: imagem (JPG)
- Saída: JSON estruturado (títulos, seções, blocos)
- Responsabilidade: inferir layout e hierarquia

### 2. Vision OCR (texto bruto)

- Entrada: mesma imagem
- Saída: texto linear sem estrutura
- Responsabilidade: fidelidade textual máxima

### 3. Ollama LLM (refinamento final)

- Entrada:
  - JSON do Donut
  - Texto do OCR
- Saída:
  - Markdown final estruturado
- Responsabilidade: reconciliar estrutura + corrigir texto + normalizar Markdown

## Regra principal

Nunca confiar em apenas uma fonte. Sempre cruzar Donut + OCR.
