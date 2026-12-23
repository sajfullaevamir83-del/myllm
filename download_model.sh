#!/usr/bin/env bash
# Скачать GGUF-модель в папку models/ параллельными range-запросами.
# Использование: ./download_model.sh <url> [имя_файла.gguf] [потоков=8]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Использование: $0 <url> [имя_файла.gguf] [потоков=8]" >&2
    exit 1
fi

URL="$1"
NAME="${2:-$(basename "${URL%%\?*}")}"
PAR="${3:-8}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${MYLLM_MODELS:-$SCRIPT_DIR/models}"
mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/$NAME"

if [ -s "$OUT" ]; then
    echo "Файл уже существует: $OUT ($(du -h "$OUT" | cut -f1))"
    exit 0
fi

# Узнаём итоговый размер (с учётом редиректов).
SIZE="$(curl -sIL --retry 3 "$URL" | awk 'tolower($1)=="content-length:" {v=$2} END {gsub(/\r/,"",v); print v}')"
if ! [[ "$SIZE" =~ ^[0-9]+$ ]] || [ "$SIZE" -le 0 ]; then
    echo "Не удалось определить размер файла. Скачиваю одним потоком..." >&2
    curl -L --retry 5 -C - -o "$OUT" "$URL"
    ls -lh "$OUT"
    exit 0
fi

CHUNK=$((4 * 1024 * 1024))
TMP="$(mktemp -d "${TMPDIR:-/tmp}/myllm_dl.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

N=$(( (SIZE + CHUNK - 1) / CHUNK ))
echo "Скачиваю $NAME: $((SIZE / 1048576)) MB, частей: $N, потоков: $PAR"
echo "$URL" > "$TMP/url"
echo "$SIZE" > "$TMP/size"
echo "$CHUNK" > "$TMP/chunk"

export TMP CHUNK
seq 0 $((N - 1)) | xargs -P "$PAR" -I{} bash -c '
    i="$1"
    url="$(cat "$TMP/url")"
    size="$(cat "$TMP/size")"
    chunk="$(cat "$TMP/chunk")"
    start=$(( i * chunk ))
    end=$(( start + chunk - 1 ))
    [ "$end" -ge "$size" ] && end=$(( size - 1 ))
    want=$(( end - start + 1 ))
    f="$TMP/part_$(printf "%06d" "$i")"
    for attempt in 1 2 3 4 5; do
        curl -sL --retry 3 --max-time 600 -r "$start-$end" -o "$f" "$url" || true
        have=$(stat -c%s "$f" 2>/dev/null || echo 0)
        [ "$have" = "$want" ] && exit 0
        sleep 1
    done
    echo "Ошибка загрузки части $i" >&2
    exit 1
' _ {}

echo "Склеиваю части..."
cat "$TMP"/part_* > "$OUT"
GOT=$(stat -c%s "$OUT")
if [ "$GOT" != "$SIZE" ]; then
    echo "Размер не совпал: получено $GOT из $SIZE. Удаляю файл." >&2
    rm -f "$OUT"
    exit 1
fi
ls -lh "$OUT"
echo "Готово. Запусти: myllm run $NAME"
