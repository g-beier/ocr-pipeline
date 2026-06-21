from pathlib import Path
import subprocess
import sys

if len(sys.argv) != 2:
    print(f"Uso: python {sys.argv[0]} <caminho-arquivo>")
    sys.exit(1)

arquivo = Path(sys.argv[1])

if not arquivo.exists():
    print(f"Arquivo não encontrado: {arquivo}")
    sys.exit(1)

SAIDA = Path("output")
SAIDA.mkdir(exist_ok=True)

subprocess.run(["docling", "--output", str(SAIDA), str(arquivo)], check=True)

md = SAIDA / f"{arquivo.stem}.md"

if md.exists():
    print(f"Salvo em: {md}")
else:
    print(f"Arquivo .md não gerado para: {arquivo.name}")
