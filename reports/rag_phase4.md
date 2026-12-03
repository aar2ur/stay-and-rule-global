# Phase 4 — Local LLM и LM Studio

## Результат и границы

Локальная Qwen3 действительно выполняла запросы через LM Studio. Проверены discovery, английский и русский текст, точная инструкция, constrained JSON и одновременные CPU E5 retrieval / GPU generation. Полная grounded RAG answer pipeline не реализована: ни corpus passages, ни final evaluation questions в LLM не передавались. Streamlit, frozen ML/NLP, корпус и retrieval configuration не изменены.

Результаты [реального выполнения](./rag_phase4_runtime.json) отделены от 63 [автоматических HTTP mock tests](../tests/test_lmstudio.py). Полный набор: **304 passed, 4 warnings in 34.90s**, без пропусков. Все прежние 241 тест проходят; четыре предупреждения относятся к прежним extreme ML inputs.

## Фактическое оборудование и установленное ПО

Начальный аудит Windows CIM, psutil и nvidia-smi подтвердил:

| Ресурс | Наблюдение |
| --- | --- |
| CPU | Intel Core i5-12500H, 12 cores / 16 logical processors |
| RAM | 16 869 548 032 bytes total, около 15.71 GiB; available в начальных снимках около 4.0–4.4 GiB |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB VRAM; до загрузки 3962 MiB free |
| NVIDIA driver | 610.62 |
| Вторая графика | Intel Iris Xe; показание CIM AdapterRAM не используется как доступная VRAM для LLM |
| Диск C | 159 782 006 784 bytes total, 27 693 846 528 bytes free в начальном снимке |
| Диск D | 351 047 512 064 bytes total, 107 273 461 760 bytes free в начальном снимке |
| LM Studio | установленная Windows desktop version 0.4.29+2; ProductVersion 0.4.29.0 |
| CLI | установленный lms, commit 138dcff |
| Runtime при выполнении | выбран llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.84.0 |

До старта порт 1234 не принимал соединения. CLI discovery запустил имеющуюся local model service; модели не были загружены в память. Затем API запущен с явным `--bind 127.0.0.1`. Windows TCP inspection подтвердил listener только на **127.0.0.1:1234**. Внешняя публикация, CORS-флаг, облачные API и оплата не использовались.

Найдены уже скачанные Qwen3-4B-Instruct-2507 Q4_K_M (2 497 280 448 bytes) и Nomic Embed Text v1.5 Q4_K_M (84 106 624 bytes, по CLI). Nomic в проект не подключён: embedding stack остаётся E5 CPU. Запросов установки desktop software и загрузки больших моделей не выполнялось; модель существовала до Phase 4. Версии Python-пакетов также не менялись.

В sandbox CIM был запрещён, а CLI service startup завис. Чтение CIM и взаимодействие с локальным LM Studio повторены через разрешённое выполнение вне sandbox. Неподдерживаемый `lms runtime ls --json` завершился ошибкой; обычный `lms runtime ls` дал нужные сведения. Эти попытки не считались успешными API-тестами.

## Происхождение и лицензия модели

- Base model: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Apache-2.0 подтверждена model metadata и [LICENSE inspected revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE).
- GGUF: [lmstudio-community/Qwen3-4B-Instruct-2507-GGUF](https://huggingface.co/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/tree/4edb920b6f14e3b9284d4502a6485103d72cde05), revision `4edb920b6f14e3b9284d4502a6485103d72cde05`.
- File: `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, **2 497 280 448 bytes** (2.497 GB, около 2.326 GiB).
- SHA-256: `8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc`; локальный файл совпал с LFS SHA-256 конкретного community revision.
- Community README называет quantizer bartowski и llama.cpp b6096. Это сторонняя конверсия исходной Qwen, не официальный GGUF от Qwen. README не объявляет отдельную лицензию конверсии и содержит community disclaimers; Apache-2.0 подтверждена для исходной модели. Точная upstream base revision, использованная quantizer, не указана; inspected base revision не выдаётся за доказанную conversion input revision.

Весов и полных checkpoint files в Git нет. Metadata и проверка происхождения записаны в [model report](./rag_phase4_model.json). Совместимость с установленным runtime подтверждена фактическими генерациями, а не только расширением GGUF.

## Настройки и память

Использованы context length **2048**, GPU offload **max**, parallel **1**, temperature **0.0**, max_tokens **256**, request timeout **90 s**, seed **42**. API identifier: `stay-rule-qwen3-4b-q4km`; проверен в `/v1/models`, ответах completions и native loaded instance. `/v1/models` также показывает downloaded/JIT models, поэтому наличие ID само по себе не доказывает, что модель уже resident. Explicit identifier исчезает после unload/TTL; скрипт не подставляет случайную модель автоматически.

`lms load --estimate-only` оценил GPU/total model memory в **2.55 GiB** при 2048 tokens и 100% offload. Это estimate runtime, не объём всей программы. При FP16 KV cache грубая формула для Qwen config: `2 × 36 layers × 8 KV heads × 128 head_dim × context × 2 bytes`, около 288 MiB при 2048 и 576 MiB при 4096; реальный runtime может использовать иные cache precision, allocation и buffers. Полная RAM LM Studio, Python, OS и других приложений оценивается только измерениями.

Фактические latency/RSS/VRAM находятся в [таблице замеров](./rag_phase4_measurements.md). При первом exploratory smoke min available RAM была **472 821 760 bytes (~451 MiB)**, E5 load 54.81 s. Последующий итоговый прогон сохранён отдельно как основной JSON; значения меняются с background workload. Наблюдалось лишь небольшое RAM headroom, хотя CUDA offload укладывался в 4 GiB VRAM и concurrent smoke прошёл.

Рекомендация для текущего 4B: сохранить context 2048 и parallel 1; до запуска E5 закрыть неиспользуемые приложения, загружать E5 один раз и переиспользовать. Не увеличивать context до рекламных 262144 по model card: текущие ресурсы для такого режима не подтверждены. Факт медленной загрузки E5 и низкой available RAM наблюдался; paging не измерялся непосредственно и не объявляется доказанной причиной.

Если освободить RAM нельзя, меньший кандидат — [LM Studio Community Qwen3-1.7B Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3-1.7B-GGUF/tree/e5e31bf4d96de5da2ce124fa86673f0be7c82346), **1 282 439 328 bytes**. Он примерно вдвое меньше по файлу; исходная [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) объявляет Apache-2.0. Это другая модель с режимами thinking/non-thinking, не замена 2507 с доказанным равным качеством. Её RAM, русские ответы и JSON здесь не тестировались. Она не скачана; переход и новая загрузка требуют отдельного решения пользователя. Официальный Qwen GGUF repo содержит Q8_0, а указанный Q4_K_M находится именно у community publisher.

## API-клиент

[LMStudioClient](../rag/lmstudio.py) использует уже установленный httpx; SDK/framework не добавлен. Контракт основан на [model listing/chat API](https://lmstudio.ai/docs/developer/openai-compat) и [structured output documentation](https://lmstudio.ai/docs/developer/openai-compat/structured-output).

Base URL допускает только loopback literals либо localhost, преобразуемый в 127.0.0.1, и path `/v1`. Удалённые hosts, credentials/query/fragment в URL и redirects отклоняются; environment proxies выключены. Клиент не скачивает и не загружает модели, не запускает сервер, не отправляет tool calls и не добавляет retrieved context. GUI/server lifecycle управляются отдельно.

| Environment variable | Default |
| --- | --- |
| LMSTUDIO_BASE_URL | http://127.0.0.1:1234/v1 |
| LMSTUDIO_MODEL_ID | отсутствует, требуется explicit ID |
| LMSTUDIO_TEMPERATURE | 0 |
| LMSTUDIO_MAX_TOKENS | 256; допустимо 1–1024, фактический context отдельно |
| LMSTUDIO_TIMEOUT_SECONDS | 90; HTTP timeout на network operation, не абсолютный deadline всей модели |
| LMSTUDIO_API_KEY | отсутствует; если local server требует auth, значение передаётся только loopback и не записывается в отчёты |

`models()` проверяет JSON envelope и уникальные nonempty IDs. `chat()` делает discovery preflight, принимает текстовые system/user/assistant messages, проверяет model identity, nonempty assistant content, finish reason и usage counters. Structured mode отправляет json_schema и дополнительно проверяет возвращённый JSON локальным jsonschema. Внешние `$ref` запрещены. Успешная валидация JSON — проверка формы, не фактической истинности текста.

Стабильные error codes: server_unavailable, timeout, transport_error, model_not_configured, model_unavailable, authentication_error, redirect_rejected, http_error, invalid_response, generation_truncated. Ошибка имеет code/retryable/http_status; произвольное тело server error не выводится пользователю. Повторных HTTP-попыток нет: после timeout генерация может продолжаться на сервере. Клиент не обещает tokenizer-based context budgeting; серверные context errors возвращаются явно. `max_tokens` ограничивает output, а не размер inputs.

## Воспроизводимый запуск

Для этого ПК установка или скачивание не нужны. В обычном PowerShell из проекта:

```powershell
lms ls --json
lms server start --port 1234 --bind 127.0.0.1
lms load qwen3-4b-instruct-2507 --gpu max --context-length 2048 --parallel 1 --identifier stay-rule-qwen3-4b-q4km --ttl 3600
$env:LMSTUDIO_BASE_URL = 'http://127.0.0.1:1234/v1'
$env:LMSTUDIO_MODEL_ID = 'stay-rule-qwen3-4b-q4km'
.venv/Scripts/python.exe -X utf8 -m rag.lmstudio_smoke --model stay-rule-qwen3-4b-q4km --reload-model --with-e5
.venv/Scripts/python.exe -X utf8 -m pytest tests/test_lmstudio.py -q -p no:cacheprovider
```

`--reload-model` выгружает только выделенный Phase 4 identifier, загружает уже имеющийся MODEL_KEY с измерением load wall time и выполняет первый запрос. Не используйте этот флаг при активных запросах к тому же identifier. Без него проверяется уже доступный model, и такой замер не называется проверенным cold load. `--with-e5` включает отдельные concurrent retrieval вызовы; их результаты в LLM не передаются. `--output` позволяет сохранить следующий прогон в другой JSON. Команды не обращаются к final questions.

Для проверки клиентского кода без GUI:

```python
from rag.lmstudio import LMStudioClient, LMStudioConfig, LMStudioError

config = LMStudioConfig(model_id="stay-rule-qwen3-4b-q4km")
try:
    with LMStudioClient(config) as client:
        print(client.models())
        result = client.chat([{"role": "user", "content": "Поздоровайся по-русски одним словом."}])
        print(result.content)
except LMStudioError as error:
    print(error.as_dict())
```

Если CLI недоступен, но установленная программа открывается: откройте LM Studio через меню Пуск; в My Models найдите уже имеющуюся Qwen3-4B-Instruct-2507 Q4_K_M; в selector модели выберите её, задайте context 2048, GPU offload max и parallel 1; в Developer включите local server на port 1234, оставив network serving выключенным. Проверьте `/v1/models` и используйте **фактически возвращённый ID**, который в GUI может отличаться от нашего CLI alias. Для точного воспроизведения identifier удобнее приведённый CLI. [Официальная инструкция local API](https://lmstudio.ai/docs/developer/openai-compat/structured-output) подтверждает Developer tab и CLI server start.

После работы освобождение ресурсов выполняется явно:

```powershell
lms unload stay-rule-qwen3-4b-q4km
lms server stop
```

На момент завершения проверки server оставлен на loopback, выделенная модель имеет idle TTL 3600 s. Программа и модель уже существовали; нового installer/model-download checkpoint не потребовалось.

## Ограничения и список изменений

В smoke использованы короткие синтетические запросы о списке вещей, точном слове и JSON. Это проверка API/языка/формата, не оценка визовой точности, grounding, prompt-injection resistance или будущей answer quality. Temperature zero/seed не гарантируют побайтовую повторяемость CUDA: уже между первым и последующими английскими ответами наблюдалось небольшое отличие формулировки. Отсутствуют streaming, tool execution, автоматический fallback и автоматические повторы.

Добавлены [клиент](../rag/lmstudio.py), [smoke CLI](../rag/lmstudio_smoke.py), [mock tests](../tests/test_lmstudio.py), этот отчёт, [model metadata](./rag_phase4_model.json), [hardware snapshot](./rag_phase4_hardware.json), [runtime JSON](./rag_phase4_runtime.json), [таблица замеров](./rag_phase4_measurements.md) и [validation report](./rag_phase4_validation.json). Исследовательские API metadata и небольшие license/README snapshots находятся только в ignored data/processed/rag_phase4. Прежние файлы Phase 3 не менялись.

Обязательные frozen hashes и regression checks подтверждены в validation report. Новых Python dependencies не установлено. Streamlit, corpus/retrieval tuning, final evaluation, commit/push/merge не выполнялись. Работа остановлена после Phase 4 до следующего одобрения.
