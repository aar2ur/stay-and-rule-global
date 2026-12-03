# Phase 3 — Embeddings, indexing and retrieval

## Границы реализации

Работа выполняется на `feature/rag`, Python 3.12.10. Корпус Phase 2B не расширен: 24 пригодные записи, Portugal/Kyrgyzstan/Turkey/France по пять, Thailand четыре. Старые pilot-записи с answer_eligible=false исключены из поиска. ML/NLP, исходные данные, notebooks и приложение не изменены. LLM generation и LM Studio здесь отсутствуют.

Поиск выдаёт **условные доказательства общих правил**, а не подтверждение личного права на въезд. Обязательные структурированные поля — destination, citizenship, passport_type, purpose. Неизвестные citizenship scope исключены. Режим personal возвращает clarification_required: свободно сформулированные исключения и персональные условия нельзя автоматически считать выполненными. В общем режиме условия, исключения, неподдержанные случаи и исходные метаданные остаются рядом с каждым результатом. Наличие совпадения не означает применимость исключения или гарантированный въезд.

## Зависимости

Перед установкой повторён dry-run с прежним [application lock](../requirements-app-lock.txt) и официальным CPU index PyTorch. Смена ранее установленных версий не потребовалась. Добавлено 30 пакетов, включая транзитивные; pypdf не устанавливался, PDF в этом этапе не обрабатываются. Точные версии находятся в [additive RAG lock](../requirements-rag-lock.txt), URL колёс и SHA-256 — в [dependency report](./rag_phase3_dependencies.json). Сохранившиеся зависимости приложения зафиксированы прежним lock; оба файла нужны для воспроизводимого окружения Windows CPython 3.12.10.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-app-lock.txt
.venv/Scripts/python.exe -m pip install --only-binary=:all: -r requirements-rag-lock.txt
.venv/Scripts/python.exe -m pip check
```

Для текущего проекта первый шаг уже выполнен. Не обновлять ML/NLP-зависимости при повторной установке. До и после RAG installation сравнивались все ранее установленные версии, а не только прямые зависимости.

## E5 и чанкинг

[Официальная модель](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) закреплена на commit `614241f622f53c4eeff9890bdc4f31cfecc418b3`; model card объявляет MIT. Загружены safetensors, tokenizer и configuration, без альтернативных ONNX/OpenVINO/PyTorch bin weights. SHA-256 весов сверяется с LFS metadata официального репозитория; локальный provenance содержит размеры и SHA-256 каждого файла.

Модель работает только на CPU: четыре PyTorch threads, seed 42, eval mode и deterministic algorithms. Для любого языка применяются `query: ` и `passage: `; выход — L2-нормализованный float32 вектор размерности 384. Encoder запрещает пустой текст, неверную размерность, NaN/Inf, ненормализованные векторы и вход сверх 512 токенов с prefix и special tokens. Повторное кодирование проверяется с atol=1e-6, rtol=1e-5.

[Чанкер](../rag/index.py) сохраняет одну короткую проверенную запись целиком: summary, topics, все conditions/exceptions/unsupported_cases. Полная metadata, evidence excerpt, URL, locator, даты и область гражданств хранятся отдельно в том же chunk payload. Стабильный chunk ID зависит от canonical JSON всей записи и версии chunker. Размеры фактических chunks — 107–219 токенов. Неподходящие или устаревшие записи пропускаются; слишком длинная атомарная запись вызывает ошибку вместо потери исключений.

## Индекс и команды

[SQLite](../rag/index.py) хранит position → chunk_id → record_id и полный JSON payload; NumPy хранит 24×384 normalized float32 vectors. Manifest содержит hashes двух файлов, schema/source/corpus hashes, модель и revision, версии библиотек, конфигурацию и дату сборки. Запись manifest выполняется последней, поэтому незаконченная сборка не считается готовым индексом. Существующий непустой каталог не перезаписывается.

При открытии проверяются hashes, текущий корпус, exact dependency versions, формат, float32/shape/norm/finite values, SQLite integrity, непрерывность mapping, canonical metadata и стабильные IDs. Повреждённый или отсутствующий индекс вызывает явную ошибку. SQLite connections закрываются явно; обнаруженная тестами блокировка файла на Windows исправлена.

```powershell
.venv/Scripts/python.exe -X utf8 -m rag.cli download-model
.venv/Scripts/python.exe -X utf8 -m rag.cli build --as-of 2026-12-02
.venv/Scripts/python.exe -X utf8 -m rag.cli search --destination KGZ --citizenship USA --method dense --query "Какие требования к паспорту для заявления на электронную визу?" --as-of 2026-12-02
.venv/Scripts/python.exe -X utf8 -m rag.cli search --destination THA --citizenship KGZ --method tfidf --query "Passport validity for tourism" --as-of 2026-12-02
```

По умолчанию модель и индекс лежат под ignored `data/processed/`; [ignore policy](../.gitignore) это покрывает. Для пересборки используйте новый каталог, например `--index data/processed/rag_index_v2`; search должен получить тот же --index. Обычный inference после download полностью локален; `local_files_only=True`, `trust_remote_code=False`. Не переносите weights в отслеживаемые файлы.

Дата `--as-of` нужна для воспроизводимого исторического эксперимента. Для текущего поиска используется сегодняшняя дата по умолчанию; не следует подставлять 2026-12-02 ради обхода истёкшего review. После 2027-01-01 существующие записи потребуют нового review. Неизвестные даты вступления нормы не заменяются датой получения; ранние исторические и более поздние периоды вне review не поддержаны.

## Поиск и выбор конфигурации

Metadata filtering выполняется **до** вычисления candidate similarities: destination, положительно проверенное citizenship или явно conditional general scope, excluded citizenships, ordinary passport, tourism, eligibility, review/effective interval и дата поездки при наличии. Особые статусы исключены. Затем TF-IDF word unigrams/bigrams или multilingual E5 cosine ранжируют один и тот же набор кандидатов. Повторяющиеся claims удаляются, равные scores упорядочены по chunk_id.

TF-IDF IDF обучается только на corpus passages; questions не используются для обучения. Англоязычные summaries ограничивают русскоязычный lexical baseline. Dense поддерживает cross-lingual запросы; bilingual smoke tests не являются оценкой качества на независимом русском наборе.

Выбран [dense top-3](../rag/retrieval_config.json), threshold строго >0.75; baseline threshold >0.0. Это зафиксированные параметры MVP, не калиброванная вероятность истинности. Hybrid не реализован: на маленьком development наборе dense уже находит все пригодные gold labels в top-3. Порог не имеет достаточной проверки на большом отрицательном наборе, поэтому результаты остаются условными evidence, а не ответом.

Пустой запрос или неполный профиль требуют уточнения; неподдержанное направление, паспорт, цель, просроченный review и отсутствие релевантных кандидатов дают insufficient_evidence. Небольшие русско-английские lexical gates распознают явную работу/учёбу, запрос инструкций и документальные вопросы вне answer index. Это ограниченный маршрутизатор, не полноценный intent classifier или доказанная защита от любой prompt injection. Retrieved text остаётся данными; никакие инструкции из него не выполняются.

## Development experiment

[Полные измерения](./rag_phase3_development.json), [краткая таблица](./rag_phase3_measurements.md), [freeze конфигурации](./rag_phase3_retrieval_freeze.json) и [реальные примеры с URL](./rag_phase3_examples.json) сохранены отдельно.

Исходные десять development questions и references неизменны. Все вопросы относятся к Кыргызстану. Четыре нормативных сценария имеют пригодные record IDs: development-001/003/005/007. В первом два relevant records, в остальных по одному. Recall@k — среднее долей найденных gold labels по четырём сценариям; MRR@5 — среднее обратного ранга первого релевантного результата, отсутствующий результат получает ноль. Это не доля из десяти и не оценка всех пяти направлений.

| Метод | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Filter violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.625 | 0.875 | 1.0 | 0.875 | 0 |
| E5 dense | 0.875 | 1.0 | 1.0 | 1.0 | 0 |

Восемь references имеют статус answerable, но четыре из них документальные: development-002/004/008/009 ссылаются на metadata/service observations вне eligible answer index. Они возвращают insufficient_evidence, учитываются как четыре незакрытых сценария и не превращаются в успешные retrieval ответы. Без расширения разрешённого corpus ответить на них через текущий answer index нельзя. На двух policy cases отдельно получены clarification_required для отсутствующего citizenship и insufficient_evidence для трудоустройства.

Финальные 24 вопроса не запускались и не просматривались для настройки. Старые regression tests продолжают только проверять сохранность и metadata финального набора; это не финальная retrieval evaluation. После фиксации конфигурации дальнейшее изменение параметров потребует нового development review, а не анализа final ошибок.

```powershell
.venv/Scripts/python.exe -X utf8 -m rag.evaluate --index data/processed/rag_benchmark_v1
.venv/Scripts/python.exe -X utf8 -m pytest -q -p no:cacheprovider
```

Первый benchmark на новом пути включает сборку; повторный использует индекс, что явно записывается в JSON. Cold latency — новый Python process с model/index load, первой query и завершением; OS filesystem cache не очищался. Warm — три повтора каждой query, отдельно приведена median четырёх нормативных случаев. Общая median десяти вопросов в основном отражает быстрые clarification/documentary gates. Memory — sampled process RSS с шагом 20 ms; это не точная сумма всех аллокаций и не GPU memory.

## Ограничения и завершение

Объём corpus и original coverage gaps не изменены. Не решены все гражданства, exceptions, TDAC, полный индийский e-Visa checklist и отдельные registration procedures. Числовые thresholds и успех на четырёх вопросах не доказывают готовность к окончательным визовым советам. Реальные all-country smoke tests проверяют только функциональность фильтров и поиска, а не юридическую полноту каждой страны.

Итоговые checksums, тесты и список изменений находятся в [validation report](./rag_phase3_validation.json). Phase 3 завершается без изменения Streamlit, без LLM, commit, push или merge. Следующий этап требует отдельного одобрения.
