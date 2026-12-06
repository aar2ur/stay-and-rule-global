# Phase 12.3 — Gemini Provider Integration

Дата: 2026-12-05. Ветка: `feature/cloud-deployment`. Исходный HEAD:
`8d00c9e9ac45f09f176e47d6c78373115849c85b`. До работы tracked/untracked Git status был чистым.
Commit, push, публикация, обучение и скачивание весов не выполнялись.

## 1. Исправление идентичности артефактов

Оба восстановленных файла **совпали с историческими локальными свидетельствами**:

| Модель | Размер, байт | SHA-256 |
| --- | ---: | --- |
| XGBoost | 352388 | `896a7b0c20f3c6c9ac7886b072c9062af09949f38d5283944432502d2f26f23f` |
| NLP original local | 4424246 | `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586` |

Повторная проверка после тестов дала те же значения. Источники:
[premerge audit](./premerge_audit.md), [NLP experiment, artifact section](./nlp_experiment.md),
[Colab binary reproducibility evidence](./nlp_colab_execution_evidence.md).
Colab hash `ad8402…` относится к другому сериализованному файлу. Это документированное
различие бинарной воспроизводимости, **не повреждение восстановленной локальной модели**
и не самостоятельный blocker. Модели не заменялись и не переобучались.

## 2. Реализованная архитектура

```text
Streamlit / CLI -> RAG preflight -> E5 dense retrieval (unchanged)
               -> evidence / applicability / date / relevance validation
               -> GenerationProvider
                  - LMStudioClient + QwenTokenCounter (local default)
                  - GeminiClient + GeminiTokenCounter (optional cloud)
               -> original schema / citation / extraction / translation guards
               -> programmatic citations + conditional answer or safe abstention
```

- [generation.py](../rag/generation.py): provider-neutral Protocol, ChatResult, GenerationError.
- [lmstudio.py](../rag/lmstudio.py): LMStudioError наследует общий error, ChatResult re-export
  сохраняет существующие imports. Loopback restrictions, model discovery, redirects,
  local payload, seed, timeout и structured validation сохранены.
- [provider_config.py](../rag/provider_config.py): `lmstudio`/`gemini`, model ID validation,
  явный приоритет environment над переданными Secrets. Key исключён из repr;
  secrets не записываются в глобальный environment или telemetry/config hash.
- [gemini.py](../rag/gemini.py): официальный Google GenAI SDK; stateless text-only
  Developer API `generate_content`, fixed HTTPS host, Vertex AI выключен.
- [grounded.py](../rag/grounded.py): отдельный config snapshot на service, provider factory,
  lazy Gemini imports, общий error handling. В обоих режимах создаётся прежний E5 Retriever.
- [app.py](../app.py): server-side Streamlit Secrets и environment selection; startup
  GenerationError сохраняет безопасный code. RAG failure не удаляет успешный ML result.
- [app.js](../ui/app.js): provider-neutral service-error подписи EN/RU.

TF-IDF не выбран вместо dense. Corpus, evaluation sets, E5 encoder, retrieval configuration,
обученные модели и frozen generation configs не изменялись. Файлы manifest по-прежнему
проверяются прежними validators.

## 3. Default модели и официальные источники

При чтении 2026-12-05 официальная [таблица цен Google](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.8-flash)
указывала бесплатные input/output tokens для Standard Free Tier `gemini-3.8-flash`.
[Карточка модели](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) подтверждает model ID.
Он выбран default **только для Gemini** и переопределяется через `GEMINI_MODEL`.
Локальный default остаётся `lmstudio`. Нет автоматической подмены модели или paid fallback.

Это проверка документации, **не проверка доступа аккаунта**. Quotas, доступность в регионе,
срок жизни модели и billing settings не проверены без ключа. Нулевая стоимость не является
свойством Python-кода: использовать только проект Free Tier без подключения платного billing;
ошибки квоты возвращаются пользователю, а не обходятся сменой ключа/модели.

Официальная [SDK documentation](https://googleapis.github.io/python-genai/) подтверждает
`models.generate_content`, `response_json_schema`, HTTP timeout/retry options.
[Structured output](https://ai.google.dev/gemini-api/docs/structured-output) и
[token counting](https://ai.google.dev/gemini-api/docs/tokens) использованы как API references.
Документация перенаправляла на официальный домен `aistudio.google.com`.

## 4. Конфигурация

Environment, PowerShell, из корня проекта:

```powershell
$env:RAG_PROVIDER = 'gemini'
$env:GEMINI_MODEL = 'gemini-3.8-flash'
# Set GEMINI_API_KEY privately in the server environment; never paste it in chat.
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Эквивалентные top-level Streamlit Secrets (placeholder, не реальный credential):

```toml
RAG_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_API_KEY = "REPLACE_PRIVATELY"
```

В Community Cloud вводить значения в Secrets settings, не в Git. Локальный
`.streamlit/secrets.toml` уже исключён из Git. Environment имеет приоритет, включая пустую
строку; пустой/отсутствующий key даёт безопасный `missing_api_key`, а не fallback на другой key.
`GOOGLE_API_KEY` намеренно не используется неявно. Arbitrary endpoint через settings не принимается.
После изменения settings/key перезапустить процесс: caches рассчитаны на одну конфигурацию
сервера, не на переключение providers по запросам публичных пользователей.

Для local mode удалить `RAG_PROVIDER` или установить `lmstudio`; прежние LM Studio startup,
loopback API и Qwen tokenizer требования остаются. Secrets доступны через Streamlit host;
CLI без Streamlit читает environment. Реальные локальные LM Studio/E5 assets в этой фазе
не восстанавливались. Приведённые команды запуска не означают готовность отсутствующего index.

## 5. Token budgeting и safety

### Local

Qwen budget остаётся 2048 context / 256 output / 96 margin с pinned tokenizer.
Gemini factory не импортирует и не инициализирует QwenTokenCounter.

### Gemini

- Application ceiling: 16384 tokens, output cap: 1024, framing margin: 256.
- `count_tokens` считает объединённые system и user texts; роль system при самой генерации
  остаётся отдельной и не превращается в user instruction.
- Установленный SDK 3.7.0 отклоняет `system_instruction` в CountTokensConfig для Developer API
  (оно разрешено только Enterprise mode). Это обнаружено тестом реальной SDK serialization
  с mock HTTP и исправлено до принятого прогона.
- Reserve дополнительно включает число UTF-8 bytes передаваемой JSON Schema: это
  консервативная эвристика, **не доказанная верхняя граница Gemini tokenization**.
- До generation отвергается overflow без truncation. После generation проверяются реальные
  prompt/completion usage, превышение reserve/ceiling и output cap; mismatch fail-closed.
- Completion usage включает visible candidate tokens и thinking tokens. Не гарантируется,
  что cap 1024 достаточен любой выбранной модели; `MAX_TOKENS` не выдаётся за успешный ответ.
  Настройка thinking mode и качество/latency требуют будущей real API проверки.

JSON Schema передаётся провайдеру и независимо проверяется локально. String enum получает
явный type; `const` заменяется эквивалентным singleton enum только в API schema.
Оригинальная локальная schema и все semantic guards продолжают проверять результат.

Сохранены: максимум два claims; whitelist citation IDs; exact whole-sentence quote и
quote-to-source mapping; numeric/negation/qualifier guards для RU; script/guarantee checks;
visa relevance gate; metadata applicability; freshness/travel-date checks; conflicting
evidence abstention; prompt injection rejection; programmatic URLs и отсутствие ML numbers
из LLM. Citation provenance не доказывает семантическую или юридическую правильность перевода.

Google tools, Search, URL context, files, function calling и automatic function execution
не включаются. Ключ остаётся серверным. Raw SDK exceptions/bodies не возвращаются UI.

Нормализованы missing key/config, auth/permission, model not found, quota 429, timeout,
transport/5xx, safety blocks, truncation, malformed envelope/JSON/schema и invalid usage.
HTTP retries: одна попытка, включая SDK level. Только invalid structured output либо прежние
repairable validation errors допускают один repair; quota/timeouts/safety не повторяются.
Generation остаётся сериализованной process lock. Это **не полноценный abuse limiter**.

## 6. Окружение и footprint

Создана ignored `.venv`, Windows Python **3.12.10**. Прямые pins:
[requirements-phase12-dev.txt](../requirements-phase12-dev.txt); полный установленный snapshot:
[requirements-phase12-dev-lock.txt](../requirements-phase12-dev-lock.txt).
Исторические locks и production requirements не заменялись.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-phase12-dev-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 -m pytest -q -p no:cacheprovider --tb=short -rs
```

SDK: google-genai 3.7.0, google-auth 2.63.3, httpx2/httpcore2 2.18.0,
pydantic 2.14.4, tenacity 9.1.4. ML/NLP computational versions совпадают с историческими:
NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1, joblib 1.6.0.
Полный snapshot содержит все транзитивные зависимости.

Matplotlib и nbformat нужны существующим synthetic/evidence regression tests;
tokenizers — сборке прежних Qwen unit tests, а не работе Gemini. Установлены только
необходимые runtime/test пакеты и их dependencies, без notebook kernel/server,
PyTorch, sentence-transformers, transformers, LM Studio или model weights.
Hugging Face Python-пакеты как зависимости tokenizers не являются скачанными весами.
Скачивание pip wheels выполнено с `--no-cache-dir`.

Измеренный размер файлов `.venv` после установки и тестов: **791089029 bytes (~754 MiB)**.
Это snapshot размера файлов, не peak disk usage, не RSS и не Linux production footprint.
RAM/startup полного E5+Gemini приложения здесь не измерены. Исторический E5 Python RSS около
1.3 GB и Cloud memory risk остаются; нельзя объявлять их решёнными этой интеграцией.

## 7. Валидация

Принятый полный прогон: **431 passed, 10 skipped, 4 warnings, 17.80 s**.
`pip check`: No broken requirements found. Editor diagnostics: no errors в изменённых
Python implementation files и новом provider test module. `git diff --check`: clean.

| Проверка | Тип свидетельства |
| --- | --- |
| Реальные восстановленные ML/NLP prediction и UI integration | Local inference; без обучения |
| LM Studio transport, loopback restrictions, schema/errors | Existing mocked regression |
| Gemini schema, finish reasons, usage/thinking, quota/timeout, malformed output | Mock SDK responses с реальными SDK response types |
| Gemini SDK request serialization, fixed host, timeout, single attempt, 429 | Настоящий SDK + MockTransport; **не real API** |
| E5 dense selection, provenance/filter/integrity gates | Existing FakeEncoder/synthetic index и mocked retriever |
| Gemini numeric/citation/quote/date/injection/visa-relevance rejection | Mocked cloud pipeline through original validators |
| Streamlit Secrets precedence и сохранение ML при Gemini failure | Local mocked provider/UI regression |
| JS request lifecycle | Existing Node-based regression |
| Frozen corpus / notebook evidence | Existing read-only validators/checksum tests |

Пропуски: **1** реальный pinned Qwen tokenizer test — tokenizer отсутствует;
**9** реальных E5 tests — pinned E5 weights отсутствуют. Весов не скачивали специально
согласно ограничениям. Real LM Studio smoke, real Gemini calls, browser E2E и Linux/Cloud
deployment в этой фазе не выполнялись. Нет проверенного real Gemini answer-quality score.

Первый collection потребовал nbformat. Первый targeted прогон выявил ошибку super constructor
при переносе LMStudioError на общий base; исправлено, затем прежние LM tests прошли.
Полный прогон также выявил зависимость FakeEncoder index tests от installed E5 package metadata.
Test-only fixture теперь подменяет **только dependency metadata** синтетического index при отсутствии
embedding stack. Production dependency_versions и его strict проверки не менялись.
Эти тесты не сертифицируют E5 installation/compatibility. Промежуточные неудачные прогоны
не выданы за успешные проверки; таблица отражает итог после исправлений.

## 8. Изменённые файлы

Implementation: [app.py](../app.py), [generation.py](../rag/generation.py),
[provider_config.py](../rag/provider_config.py), [gemini.py](../rag/gemini.py),
[grounded.py](../rag/grounded.py), [lmstudio.py](../rag/lmstudio.py), [app.js](../ui/app.js).
Tests: [test_gemini.py](../tests/test_gemini.py), [test_rag_retrieval.py](../tests/test_rag_retrieval.py).
Environment: [direct pins](../requirements-phase12-dev.txt), [snapshot](../requirements-phase12-dev-lock.txt).
Documentation: [README](../README.md), этот отчёт.

## 9. Оставшиеся blockers и следующий этап

1. Публичный inference/redistribution trained artifacts и retained corpus excerpts требуют
   отдельного licensing review. NLP CC BY-NC и source-specific terms не считаются автоматически
   разрешающими public use; permission этой фазой не устанавливается.
2. Git clone не содержит ignored ML/NLP binaries, E5 weights/provenance или SQLite/NumPy index.
   Нужен согласованный licensed artifact delivery. Ничего не публиковалось.
3. Minimal phase environment не является production E5 environment: strict dependency manifest
   требует полноценного совместимого embedding stack. Нужны Linux Python 3.12 dependency
   validation, проверка hashes/assets и целевая resource measurement без ослабления guards.
4. Нужен отдельный real API smoke с приватно настроенным key, доступом Free Tier и согласованной
   передачей вопросов/профиля Google. Free-tier data handling требует privacy notice; не передавать
   passport numbers или другую лишнюю чувствительную информацию.
5. Нужны per-session/global request limits и bounded queue. Process lock не ограничивает
   суммарную квоту; один запрос может вызвать до двух countTokens и двух generateContent calls.
   SDK timeout действует на HTTP call, не на весь workflow; вместе с E5 cold start/repair возможен
   UI timeout. Не обещается zero-cost SLA либо стабильная latency.
6. Корпус требует текущего source review; frozen review expiry не продлевается технической
   интеграцией. Существующие narrow scope и safe abstentions должны остаться.

**Вердикт:** optional Gemini provider реализован и локально проверен mocked tests;
полноценный E5+Gemini runtime и публичный deployment ещё не подтверждены/не разрешены.
Остановка после реализации и local validation. Commit/push и следующий этап — только после approval.
