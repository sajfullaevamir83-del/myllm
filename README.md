# myllm

Лёгкий локальный ИИ-ассистент в терминале на базе [llama.cpp](https://github.com/ggml-org/llama.cpp) и GGUF-моделей.

## Возможности

- работа с локальными `.gguf` моделями без сети;
- выбор модели по номеру или имени (`myllm use`) с сохранением между запусками;
- диалог с историей, системным промптом и прикреплением файлов;
- управление контекстом, температурой, `min_p`, потоками и слоями GPU через конфиг, переменные окружения или CLI-флаги;
- аккуратное кэширование префикса диалога в KV-кэше;
- технические логи llama.cpp скрыты по умолчанию (включаются через `--verbose`).

## Требования

- Linux, компилятор C++17, CMake >= 3.14;
- `llama.cpp` в папке `llama.cpp/` внутри проекта, собранный с `BUILD_SHARED_LIBS=ON`.

## Сборка

```bash
# 1. Зависимость llama.cpp (если ещё не склонирована)
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=ON
cmake --build llama.cpp/build -j"$(nproc)"

# 2. Сам myllm
cmake -S . -B build
cmake --build build -j"$(nproc)"
```

Если `llama.cpp` собран в другом месте, путь можно передать так:

```bash
cmake -S . -B build -DLLAMA_BUILD_DIR=/путь/к/llama.cpp/build
```

Бинарник можно прокинуть в `PATH`:

```bash
ln -s "$PWD/build/myllm" ~/.local/bin/myllm
```

## Модели

Модели лежат в `models/` (или в пути из `MYLLM_MODELS`). Скачать модель можно скриптом:

```bash
./download_model.sh <url_на_gguf> имя_файла.gguf [потоков]
```

## Использование

```bash
myllm list                  # список моделей, выбранная отмечена *
myllm use 1                 # выбрать модель по номеру
myllm use qwen2.5-coder     # или по имени (без .gguf тоже можно)
myllm run                   # запустить чат с выбранной моделью
myllm run 2                 # запустить конкретную модель по номеру
myllm config                # текущие настройки и пути
myllm help                  # справка
```

### CLI-флаги

Флаги можно ставить перед командой (и в большинстве случаев после неё):

```bash
myllm --ctx 4096 --temp 0.6 --gpu-layers 20 run
myllm -v run                 # показать технические логи llama.cpp
myllm --threads 4 --max-tokens 256 run
```

| Флаг | Что задаёт |
|---|---|
| `-v`, `--verbose` | технические логи llama.cpp |
| `--ctx N` | размер контекста |
| `--batch N`, `--ubatch N` | размеры батчей |
| `--max-tokens N`, `--max-gen N` | лимит токенов ответа |
| `--temp X`, `--temperature X` | температура 0..3 (0 = жадная генерация) |
| `--min-p X` | min-p сэмплирование 0..1 |
| `--threads N` | потоки генерации |
| `--threads-batch N` | потоки batch-обработки |
| `--gpu-layers N`, `-ngl N` | слоёв на GPU (0 = CPU, -1 = все) |

### Файл настроек

Файл `~/.config/myllm/config` (пример — `config.example`) в формате `key=value`:

```ini
ctx=4096
max_tokens=512
temp=0.7
min_p=0.05
threads=4
threads_batch=4
gpu_layers=0
verbose=false
```

Приоритет: значения по умолчанию → файл настроек → переменные окружения → CLI-флаги.

Переменные окружения: `MYLLM_CTX`, `MYLLM_BATCH`, `MYLLM_UBATCH`, `MYLLM_MAX_TOKENS`, `MYLLM_TEMP`, `MYLLM_MIN_P`, `MYLLM_THREADS`, `MYLLM_THREADS_BATCH`, `MYLLM_GPU_LAYERS`, `MYLLM_VERBOSE`.

Пути: `MYLLM_MODELS` — папка моделей; `MYLLM_CONFIG_DIR` — папка конфигурации (`~/.config/myllm`); `MYLLM_CONFIG` — файл выбранной модели; `MYLLM_CONFIG_FILE` — файл настроек; `MYLLM_PROMPT_FILE` — системный промпт.

### Команды в чате

`/help`, `/models`, `/model <имя|номер>`, `/new`, `/system`, `/add <файл>`, `/files`, `/drop`, `/compact`, `/undo`, `/retry`, `/max <n>`, `/temp <x>`, `/min_p <x>`, `/threads [n] [batch]`, `/stats`, `/save <файл>`, `/exit`.

Системный промпт по умолчанию берётся из `system_prompt.txt` рядом с проектом.

## Проверка

```bash
./tests/smoke.sh
```

Скрипт проверяет `help`, `list`, `use`, `config`, разбор файла настроек и CLI-флагов, не загружая модель.
