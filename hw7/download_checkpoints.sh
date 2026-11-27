#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$ROOT/.checkpoint_downloads"
BASE="https://github.com/RuNatco/HSE_LLM_HW/releases/download/hw7-results"
mkdir -p "$CACHE"
curl -fL --retry 5 --retry-delay 3 "$BASE/checkpoints.json" -o "$CACHE/checkpoints.json"
python3 - "$CACHE/checkpoints.json" > "$CACHE/parts.tsv" <<'PY'
import json, sys
with open(sys.argv[1]) as file:
    manifest = json.load(file)
for archive in manifest['archives']:
    for part in archive['parts']:
        print(part['name'] + '\t' + part['sha256'])
PY

while IFS=$'\t' read -r name expected; do
    echo "Скачивание $name"
    curl -fL --retry 5 --retry-delay 3 --continue-at - "$BASE/$name" -o "$CACHE/$name"
    python3 - "$CACHE/$name" "$expected" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], 'rb') as file:
    for block in iter(lambda: file.read(8 * 1024**2), b''):
        h.update(block)
if h.hexdigest() != sys.argv[2]:
    raise SystemExit('Контрольная сумма части архива не совпала: ' + sys.argv[1])
PY
done < "$CACHE/parts.tsv"

for model in awq_massive student_sft; do
    echo "Распаковка $model"
    cat "$CACHE/$model.tar.gz.part-"* | tar -xz -C "$ROOT"
done

python3 - "$CACHE/checkpoints.json" "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2])
for item in manifest['weights']:
    path = root / item['path']
    if path.stat().st_size != item['bytes']:
        raise SystemExit('Неверный размер: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024**2), b''):
            h.update(block)
    if h.hexdigest() != item['sha256']:
        raise SystemExit('Контрольная сумма весов не совпала: ' + str(path))
print('Готово: AWQ MASSIVE и лучший ученик восстановлены и проверены.')
PY
rm -rf "$CACHE"
