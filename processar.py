from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import shutil
import sys

if len(sys.argv) != 2:
    print(f"Uso: python {sys.argv[0]} <nome-diretorio>")
    sys.exit(1)

nome = sys.argv[1]
ENTRADA = Path("input") / nome
SAIDA = Path("output") / nome

SAIDA.mkdir(exist_ok=True)

def processar(arquivo):
    subprocess.run(
        ["docling", str(arquivo)],
        check=True
    )

    md = Path(f"{arquivo.stem}.md")

    if md.exists():
        shutil.move(md, SAIDA / md.name)

arquivos = [
    f for f in ENTRADA.rglob("*")
    if f.suffix.lower() in {".jpg", ".jpeg"}
]

with ThreadPoolExecutor(max_workers=4) as executor:
    executor.map(processar, arquivos)