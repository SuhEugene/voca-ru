#!/bin/sh
# Rebuild .cache/models/corpus-ru from the published dataset. The directory was
# deleted on 2026-11-29 as fully reproducible: the dataset carries the audio
# bytes inside its parquet shards, so this is a download plus an unpack.
#
#   sh scripts/gen/fetch-corpus.sh
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT="$ROOT/.cache/models/corpus-ru"
PY="$ROOT/.cache/venvs/r4/bin/python"

. "$ROOT/scripts/cache-env.sh"
mkdir -p "$OUT"

# One --include flag: repeating it keeps only the last pattern.
"$ROOT/.cache/venvs/r4/bin/hf" download SuhEugene/voca-ru-corpus --repo-type dataset \
  --include "data/*" "annotations/*" "texts/*" \
  "manifest.jsonl" "review.jsonl" "screen-stats.json" \
  --local-dir "$OUT/hub"

"$PY" "$ROOT/scripts/extract-parquet-audio.py" --parquet "$OUT/hub" --out "$OUT/corpus-final"
cp "$OUT/hub/manifest.jsonl" "$OUT/hub/review.jsonl" "$OUT/hub/screen-stats.json" "$OUT/corpus-final/"
mv "$OUT/hub/annotations" "$OUT/parquet-annotations"
mv "$OUT/hub/texts" "$OUT/parquet-texts"
mv "$OUT/hub/data" "$OUT/parquet"
rm -rf "$OUT/hub"
echo "corpus restored in $OUT/corpus-final"
