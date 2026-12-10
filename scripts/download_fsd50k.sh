#!/usr/bin/env bash
# Download FSD50K (Zenodo record 4060432) into $N9_DATA/fsd50k/.
# Split-archive parts are downloaded with md5 verification, concatenated, and
# extracted. Run detached (nohup); see AGENTS.md for the run-dir convention.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
set -a; . ./.env; set +a

DEST="${N9_DATA:?}/fsd50k"
mkdir -p "$DEST"
cd "$DEST"

BASE="https://zenodo.org/api/records/4060432/files"

# filename|size_bytes|md5  (from Zenodo API, record 4060432)
FILES=(
  "FSD50K.dev_audio.z01|3221225472|faa7cf4cc076fc34a44a479a5ed862a3"
  "FSD50K.dev_audio.z02|3221225472|8f9b66153e68571164fb1315d00bc7bc"
  "FSD50K.dev_audio.z03|3221225472|1196ef47d267a993d30fa98af54b7159"
  "FSD50K.dev_audio.z04|3221225472|d088ac4e11ba53daf9f7574c11cccac9"
  "FSD50K.dev_audio.z05|3221225472|81356521aa159accd3c35de22da28c7f"
  "FSD50K.dev_audio.zip|2306663327|c480d119b8f7a7e32fdb58f3ea4d6c5a"
  "FSD50K.eval_audio.z01|3221225472|3090670eaeecc013ca1ff84fe4442aeb"
  "FSD50K.eval_audio.zip|3037675767|6fa47636c3a3ad5c7dfeba99f2637982"
  "FSD50K.ground_truth.zip|334701|ca27382c195e37d2269c4c866dd73485"
  "FSD50K.metadata.zip|6700838|b9ea0c829a411c1d42adb9da539ed237"
  "FSD50K.doc.zip|6984|3516162b82dc2945d3e7feba0904e800"
)

dl() { # dl <filename>
  local f="$1"
  echo "[$(date -Is)] downloading $f"
  wget -q -c -O "$f" "$BASE/$f/content"
}

md5ok() { # md5ok <file> <expected>
  echo "[$(date -Is)] md5sum $1"
  local got
  got="$(md5sum "$1" | awk '{print $1}')"
  [[ "$got" == "$2" ]] || { echo "MD5 MISMATCH for $1: got $got want $2" >&2; return 1; }
}

for entry in "${FILES[@]}"; do
  IFS='|' read -r f size md5 <<< "$entry"
  if [[ -f "$f" ]]; then
    if md5ok "$f" "$md5" 2>/dev/null; then
      echo "[$(date -Is)] $f already present and verified"
      continue
    else
      echo "[$(date -Is)] $f present but corrupt; re-downloading"
      rm -f "$f"
    fi
  fi
  dl "$f"
  md5ok "$f" "$md5"
done

echo "[$(date -Is)] all parts downloaded and verified"

# Concatenate split archives and extract.
for split in dev_audio eval_audio; do
  if [[ "$split" == "dev_audio" ]]; then
    parts=(FSD50K.dev_audio.z01 FSD50K.dev_audio.z02 FSD50K.dev_audio.z03 FSD50K.dev_audio.z04 FSD50K.dev_audio.z05 FSD50K.dev_audio.zip)
    out="FSD50K.dev_audio.full.zip"
  else
    parts=(FSD50K.eval_audio.z01 FSD50K.eval_audio.zip)
    out="FSD50K.eval_audio.full.zip"
  fi
  if [[ -d "FSD50K.$split" ]]; then
    echo "[$(date -Is)] FSD50K.$split already extracted; skipping"
    continue
  fi
  echo "[$(date -Is)] concatenating ${parts[*]} -> $out"
  cat "${parts[@]}" > "$out"
  echo "[$(date -Is)] extracting $out"
  python3 -m zipfile -e "$out" "FSD50K.$split"
  rm -f "$out"
  echo "[$(date -Is)] extracted FSD50K.$split"
done

echo "[$(date -Is)] FSD50K download complete"
