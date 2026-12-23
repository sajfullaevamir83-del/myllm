#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/build/myllm}"

if [ ! -x "$BIN" ]; then
    echo "Не найден исполняемый файл: $BIN" >&2
    exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
export MYLLM_CONFIG_DIR="$TMP/config"
export MYLLM_CONFIG="$TMP/config/selected_model"
export MYLLM_CONFIG_FILE="$TMP/config/config"

fail() { echo "FAIL: $*" >&2; exit 1; }

out="$("$BIN" help)"
[[ "$out" == *"myllm use"* ]] || fail "help не содержит описание use"
[[ "$out" == *"--gpu-layers"* ]] || fail "help не содержит описание флагов"

out="$("$BIN" list)"
[[ "$out" == *"Доступные модели"* ]] || fail "list не вывел список моделей"

# Настройки из файла
mkdir -p "$TMP/config"
printf 'ctx=1024\ntemp=0.5\nmin_p=0.1\nverbose=false\n' > "$TMP/config/config"
out="$("$BIN" config)"
[[ "$out" == *"1024 /"* ]] || fail "ctx из конфига не применился"
[[ "$out" == *"0.50 / 0.10"* ]] || fail "temp/min_p из конфига не применились"

# CLI-флаги перекрывают конфиг
out="$("$BIN" --ctx 4096 --temp 0.2 config)"
[[ "$out" == *"4096 /"* ]] || fail "CLI --ctx не применился"
[[ "$out" == *"0.20 /"* ]] || fail "CLI --temp не применился"

# Несуществующая модель
if "$BIN" use __no_such_model__.gguf >/dev/null 2>&1; then
    fail "use несуществующей модели должен возвращать ошибку"
fi

# Если модели есть — проверяем выбор по номеру
if "$BIN" list | grep -q '1\. .*\.gguf'; then
    "$BIN" use 1 >/dev/null
    [[ -s "$TMP/config/selected_model" ]] || fail "файл выбранной модели не создан"
    out="$("$BIN" use)"
    [[ "$out" == *"Выбранная модель"* ]] || fail "use без аргумента не показал модель"
fi

# Неверные параметры
if "$BIN" --bad-option >/dev/null 2>&1; then
    fail "неизвестный флаг должен возвращать ошибку"
fi
if "$BIN" --ctx abc config >/dev/null 2>&1; then
    fail "некорректный --ctx должен возвращать ошибку"
fi

echo "Smoke-тест пройден."
