# Phase 12.4 — Cloud Resource Optimization

Ветка `feature/cloud-deployment`. Реальные результаты владельца проекта внесены в
[Phase 12.3B](./phase12_3b_real_api_verification.md): у 3.8 Flash два HTTP 504;
у 3.5 Flash-Lite шесть успешных вызовов, включая EN/RU и отказ на синтетических данных.
Замеры генерации: 2989 / 1376 / 1253 ms; thinking tokens = 0. Это не измерение
качества или задержки полного RAG. Новых вызовов Gemini не было.

## Что изменилось

- [provider_config.py](../rag/provider_config.py): Gemini default — `gemini-3.5-flash-lite`;
  `GEMINI_MODEL` переопределяет его. LM Studio остаётся локальным режимом по умолчанию,
  облачный процесс должен быть явно настроен на `RAG_PROVIDER=gemini`.
- [retrieval.py](../rag/retrieval.py) и [grounded.py](../rag/grounded.py): сервис открывает
  уже собранный индекс при первом валидном RAG-запросе. Прежние фильтры запроса и
  применимости выполняются до инициализации E5; только первый dense-запрос с применимыми
  кандидатами создаёт encoder. Lock защищает первый load от параллельных дубликатов.
  TF-IDF строится только при явном использовании старого lexical режима; это не
  fallback и не путь production dense-запроса. SQLite/NumPy не пересобираются при
  старте, при Streamlit rerun или при отсутствии артефакта.
- Streamlit resource caches для ML, NLP и RAG сохранены: один загруженный ресурс
  разделяется сессиями одного процесса, без кэша пользовательских вопросов или ответов.
  Новый процесс/перезапуск неизбежно загружает ресурсы заново.
- [rag.cli verify](../rag/cli.py) открывает индекс через прежний `LocalIndex` и выводит
  manifest без загрузки encoder. Проверки provenance, applicability, freshness,
  citations, numeric guards и abstention не ослаблены.

## Linux runtime

[requirements-cloud.txt](../requirements-cloud.txt) — отдельный профиль для Linux
x86_64, CPython 3.12 и glibc ≥ 2.28. В нём закреплены прямые runtime/embedding
зависимости, но не все транзитивные версии. Training, notebook, plotting, pytest,
CUDA-пакеты и отдельные зависимости локального LLM не включены. `tokenizers` нужен
E5; это не загрузка Qwen. Torch закреплён прямой ссылкой на официальный CPU wheel,
без дополнительного package index; `xgboost-cpu` выбран вместо GPU-capable дистрибутива.
В одном окружении не устанавливать одновременно `xgboost` и `xgboost-cpu`: оба
предоставляют один import namespace.

**Проверки метаданных без установки:** официальный [CPU wheel index PyTorch](https://download.pytorch.org/whl/cpu/torch/)
содержит выбранный CPython 3.12 wheel; HEAD вернул 200 и 209 530 490 байт.
PyPI подтвердил [XGBoost CPU Linux wheel](https://pypi.org/project/xgboost-cpu/3.4.1/#files)
размером 5 796 137 байт и подходящие Linux/универсальные wheels для NumPy, pandas,
SciPy, scikit-learn, sentence-transformers, transformers, tokenizers, Hugging Face Hub
и Google GenAI. Проверены базовые требования версий sentence-transformers,
transformers и SDK. **Это не полный Linux resolver/install test**. Следующая
проверка после одобрения: чистый Linux install с `--only-binary=:all:`, `pip check`,
проверка отсутствия CUDA wheels, фиксация полного lock с хешами, импорт и smoke
обеих доверенных joblib с эталонными прогнозами/классами. Сериализация Windows →
Linux и совместимость с `xgboost-cpu` ещё не доказаны.

Корневой профиль для старых установок оставлен без изменений. Community Cloud
не выбирает произвольное имя dependency-файла: при будущей подготовке deploy checkout
сделать проверенный Linux lock единственным manifest по
[правилам обнаружения зависимостей Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
(например, как корневой `requirements.txt`). Сейчас это не deployment-ready branch.

## E5: сохранить baseline, ONNX проверить отдельно

Оставлен `intfloat/multilingual-e5-small` на
[ревизии 614241f622f53c4eeff9890bdc4f31cfecc418b3](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
с текущим tokenizer, pooling из SentenceTransformer-модулей модели, лимитом 512
без silent truncation, префиксами `query: ` / `passage: ` и float32 L2-нормализацией
384-мерных векторов. Код encoder и ranking thresholds не менялись.

- **CPU PyTorch:** самый прямой способ сохранить поведение; исключает CUDA,
  но не стоимость загрузки FP32 весов и процесса Python.
- **ONNX Runtime CPU:** кандидат на уменьшение runtime footprint. По
  [документации Sentence Transformers](https://sbert.net/docs/sentence_transformer/usage/efficiency.html),
  при запуске ONNX-графа вне wrapper нужно отдельно воспроизвести pooling
  по attention mask и нормализацию. Замена только backend внутри wrapper
  не гарантирует исключения Torch из дерева зависимостей. Начать с FP32,
  граф экспортировать или верифицировать относительно той же pinned revision;
  INT8 — отдельный эксперимент: может изменить ранжирование и пересечение порога.
- Перед принятием альтернативы: на фиксированном EN/RU наборе сравнить
  tokenizer/батчи и edge cases, размерность, конечность, норму, drift cosine
  относительно Torch; потребовать одинаковые candidate IDs, top-k порядок и
  решения около порога на проверяемой выборке. Сравнить baseline и два режима
  (новый query encoder + старый индекс; новый encoder + отдельно построенный
  индекс). Если режимы расходятся, не подменять runtime и не смешивать индексы.
  Измерить peak RSS, cold/warm latency и проверить цитаты и отказы отдельно.
  ONNX, квантование и иные runtime **не установлены и не приняты**, parity не измерен.

## Подготовка и безопасная доставка

Выполнять **после одобрения загрузок** в изолированном Linux builder с тем же
полным lock, commit и версией SQLite, что и целевой runtime. Сохранить текущие
правила Git EOL; manifest привязан к байтам checkout, не к эквивалентному JSON.

1. Проверить frozen corpus: `python -m rag.corpus`. Зафиксировать batch date
   review: дату передавать явно, не продлевать её ради прохождения gate.
2. В чистом staging загрузить ровно pinned E5 через `python -m rag.cli download-model`
   (проверка ревизии, MIT, LFS hash весов и provenance), затем собрать индекс в
   отдельном пустом каталоге: `python -m rag.cli build --index "$STAGED_INDEX" --as-of "$REVIEW_DATE"`.
   `REVIEW_DATE` — одобренная дата обзора корпуса в формате ISO, а не runtime override.
3. Запустить `python -m rag.cli verify --index "$STAGED_INDEX"`. Loader проверяет
   exact dependency versions, corpus digests, SHA-256 обоих payload, SQLite
   integrity, mapping и норму векторов. Повторить build в другом пустом
   каталоге с тем же seed и датой; сравнить manifest и payload SHA-256 в этой
   платформе. Cross-platform byte equality не обещана. Текущая freshness
   проверяется при retrieval даже для успешно открытого индекса.
4. Передать только согласованные файлы через приватный канал с ограниченным
   доступом. Зафиксировать commit, lock hash, дату и отдельный доверенный SHA-256
   allowlist всех файлов (включая оба manifests и E5 config/tokenizer/weights)
   вне архива. На Linux проверить `sha256sum --strict --check "$TRUSTED_SHA256SUMS"`
   из чистого staging **до** загрузки/распаковки в runtime paths: архив до распаковки
   сверить с отдельно подтверждённым digest, распаковывать только разрешённые
   обычные файлы без ссылок, повторно проверить распакованные файлы. Проверить отсутствие
   лишних файлов; подготовить read-only release и активировать его целиком после checks.
   Hash из того же непроверенного архива не доказывает происхождение.
5. Из проверенного staging положить ML/NLP в default `models/`, E5 в
   `data/processed/rag_models/e5-small`, индекс в `data/processed/rag_index`
   до приёма трафика. Подтверждённые hashes: XGBoost
   `896a7b0c20f3c6c9ac7886b072c9062af09949f38d5283944432502d2f26f23f`;
   original local NLP
   `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586`.
   Joblib исполняет pickle: не принимать пользовательскую загрузку или сетевой URL
   и не загружать данные до проверки доверия. Приложение не скачивает и не строит
   индекс автоматически; механизм private provisioning Community Cloud пока не
   согласован. Если он недоступен за $0 или не разрешён лицензиями, не публиковать
   обходным способом: оставить текущий runtime локальным.

## Footprint: замеры отдельно от оценок

| Что | Данные | Тип |
| --- | ---: | --- |
| Windows venv без E5 stack | 791 089 029 байт (~754 MiB) | Файлы в текущем окружении |
| XGBoost + original NLP | 4 776 634 байта (~4.56 MiB) | Восстановленные файлы, хеши повторно совпали |
| App import / ML load / NLP load | 1.55–1.84 s / 1.40–1.42 s / 0.36 s | Два свежих Windows Python процесса без UI server, E5 или API |
| Cache hits ML / NLP | 0.122 / 0.057 ms | Один повтор в том же процессе; тот же объект |
| Peak working set | 331 522 048 байт (~316 MiB) | Windows process: import и оба load, один прогон, не Linux RSS |
| Linux Torch CPU wheel / XGBoost CPU wheel | ~200 MiB / ~5.53 MiB | HTTP HEAD / PyPI metadata; не установленные размеры |
| E5 / index | 493 292 828 / 169 575 байт | [Исторический Windows замер](./rag_phase3_measurements.md) |
| E5 load / peak RSS | 18.184 s и 43.067 s в разных условиях / ~1.24 GiB в Phase 3 | [История Phase 3](./rag_phase3_measurements.md), [Phase 4](./rag_phase4_measurements.md), не Cloud |

Оценка до запроса разрешения: CPU wheel + pinned E5 payload — **~670 MiB
скачивания** до остальных wheels. Планировать **2–3 GiB свободного диска**
под установленное Linux окружение, веса и временный staging (больше при хранении
старого релиза или wheel cache). Это грубая оценка, не результат установки.
Планировать **порядка 1–2 GiB peak RAM** для полного процесса как диапазон
для замера, не предел; cold E5 может занять десятки секунд. Исторические замеры
не складываются с новым working set напрямую. Проверить Linux peak при первом
RAG после ML/NLP, конкурентном старте и wake-from-sleep; фиксировать startup
отдельно от первой валидной генерации. [Лимиты Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
не гарантируют нужную память конкретному приложению. Отсутствие Qwen не снимает риск E5 OOM.

## Валидация и открытые блокеры

- Windows Python 3.12.10: **431 passed, 10 skipped, 4 ожидаемых предупреждения**.
  Пропуски — 9 тестов с реальным E5 и 1 с Qwen tokenizer. Проверен single-flight:
  общая фабрика сервиса не загружает encoder; при параллельном первом обращении
  он создаётся один раз. Остальные retrieval/regression тесты используют существующие fixtures.
- JavaScript request lifecycle, `pip check` текущей Windows venv и `git diff --check` — успешно.
  Не считать Windows `pip check` проверкой Linux профиля.
- `python -m rag.corpus` прошёл: 29 записей, 22 источника, 24 answer-eligible
  записи на дату аудита корпуса, 10 development и 24 final вопроса. Это проверка
  сохранённого корпуса, не подтверждение актуальности правил на дату поездки.
- Сохраняются отдельные проверки разрешений на публичный inference/redistribution
  для XGBoost, NLP (Zenodo CC BY-NC и происхождение данных), сохранённых отрывков
  и индекса корпуса; E5 MIT требует соблюдения условий и сохранения notices.
  Право доставки, цитирования и передачи материалов внешнему провайдеру не
  следует из технической возможности загрузки.
- Без одобренных CPU stack/E5 assets не выполнены Linux dependency resolution,
  реальная сборка/проверка индекса, ONNX parity и замер полного cloud runtime.
  Бесплатность для проекта и провизионный канал не гарантированы.

Ни тяжёлые зависимости, ни веса не устанавливались/не скачивались. Нет retraining,
изменений corpus/evaluation, commit, push или deployment. На этом этап остановлен.
