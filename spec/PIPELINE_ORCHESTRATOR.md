# Pipeline Orchestrator

## Etapas

1. Load image from input folder
2. Run Donut inference
3. Run Vision OCR
4. Send both outputs to Ollama
5. Save Markdown result

## Estrutura de pastas

input/
output/
tmp/

## Output final

output/{document_id}.md
