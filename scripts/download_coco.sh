#!/usr/bin/env bash
# Download COCO 2017 (train/val images + instances annotations) into
# $N9_DATA/coco/. Run detached (nohup); see AGENTS.md for the run-dir convention.
# images.cocodataset.org publishes no official checksums, so sizes are checked
# against the server Content-Length.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
set -a; . ./.env; set +a

DEST="${N9_DATA:?}/coco"
mkdir -p "$DEST"
cd "$DEST"

# filename|url|expected_size_bytes (HEAD Content-Length, 2026-12-10)
FILES=(
  "train2017.zip|http://images.cocodataset.org/zips/train2017.zip|19336861798"
  "val2017.zip|http://images.cocodataset.org/zips/val2017.zip|815585330"
  "annotations_trainval2017.zip|http://images.cocodataset.org/annotations/annotations_trainval2017.zip|252907541"
)

for entry in "${FILES[@]}"; do
  IFS='|' read -r f url size <<< "$entry"
  if [[ -f "$f" ]]; then
    got="$(stat -c %s "$f")"
    if [[ "$got" == "$size" ]]; then
      echo "[$(date -Is)] $f already present (size $got)"
      continue
    else
      echo "[$(date -Is)] $f present but wrong size ($got != $size); re-downloading"
      rm -f "$f"
    fi
  fi
  echo "[$(date -Is)] downloading $f from $url"
  wget -q -c -O "$f" "$url"
  got="$(stat -c %s "$f")"
  if [[ "$got" != "$size" ]]; then
    echo "SIZE MISMATCH for $f: got $got want $size" >&2
    exit 1
  fi
done

echo "[$(date -Is)] all COCO archives downloaded"

for f in train2017.zip val2017.zip annotations_trainval2017.zip; do
  dir="${f%.zip}"
  if [[ -d "$dir" ]] || [[ -d "annotations" && "$f" == "annotations_trainval2017.zip" ]]; then
    echo "[$(date -Is)] $f already extracted; skipping"
    continue
  fi
  echo "[$(date -Is)] extracting $f"
  python3 -m zipfile -e "$f" .
done

echo "[$(date -Is)] COCO download complete"
