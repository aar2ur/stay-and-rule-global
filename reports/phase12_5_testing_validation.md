# Phase 12.5 — Full pipeline testing and cloud validation

## Итог

Работа выполнена на `feature/cloud-deployment`; изменения Phase 12 сохранены.
Реальные ML/NLP, CPU E5, frozen corpus и dense index прошли проверки под Windows.
Все четыре workflow проверены через Streamlit callbacks; для двух RAG workflow
только генерация была подставной. **Linux runtime и облачный деплой не сертифицированы.**
Новых запросов Gemini не было. Ранее подтверждённые шесть вызовов Flash-Lite —
[синтетический smoke Phase 12.3B](./phase12_3b_real_api_verification.md), не полный RAG.

## Окружение и целостность

- До установки свободно 45 007 089 664 байта (~41,9 GiB). Использовано существующее
  Windows CPython 3.12.10 окружение; установка через pip `--no-cache-dir --only-binary=:all:`.
  Windows CPU wheel занял 126,6 MB при загрузке. Установлены Torch **2.15.0+cpu**,
  Sentence Transformers **6.3.0**, Transformers **5.25.0**, HF Hub **2.5.0** и
  необходимые зависимости; `torch.version.cuda=None`, `torch.cuda.is_available()=False`.
  `pip check` прошёл.
- [Pinned E5](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3):
  ревизия `614241f622f53c4eeff9890bdc4f31cfecc418b3`, MIT в метаданных.
  Загрузка анонимная, без ONNX/GPU вариантов; 10 файлов, 493 292 828 байт.
  SHA-256 `model.safetensors` совпал с HF LFS: `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`.
  Encoder при офлайн-загрузке проверил SHA-256 файлов из provenance.
- Проверка `rag.corpus` прошла: 29 записей, 22 источника, 5 направлений,
  24 answer-eligible записи на дату аудита, 10 development/24 final вопросов.
  `rag.cli build --as-of 2026-12-02` и `rag.cli verify` прошли при `HF_HUB_OFFLINE=1`.
  Индекс: 24 × 384, float32 L2; загрузчик проверил corpus/dependency stamps,
  хеши payload, SQLite integrity и отображение записей. Индекс игнорируется Git.
  Дата сборки нужна для воспроизводимости; она не отключает freshness checks.

| Артефакт | SHA-256 |
| --- | --- |
| XGBoost, исходный joblib | `896a7b0c20f3c6c9ac7886b072c9062af09949f38d5283944432502d2f26f23f` |
| NLP, original local joblib | `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586` |
| Index manifest | `345271ad5554fd7d8a94add72ce3a8bc286d6026c26e0f66feed033e09f5960c` |
| Index vectors.npy | `640f99ed8cc8b72ae94de925b6a1371b43b39efd7c7be4e45f32d1d82ce9e504` |
| Index evidence.sqlite3 | `f3fc9619efbf1b1715a3ff4a257584f5406449156ab3ed51d2a7825fc3faf418` |

Обе joblib совпали с историческими локальными checksum. Формат, данные, ML/NLP,
корпус и evaluation datasets не изменены. Не использовались CUDA, LM Studio или Qwen.

## Паритет, замеры и workflow

Сравнение с [Phase 3 dense baseline](./rag_phase3_development.json): та же дата
2026-12-02, `k=5`, pinned E5, те же SHA-256 development questions/references.
**10/10** статусов и порядков record IDs совпали; max absolute score delta **0**.
На 4 regulatory ranking cases Recall@1/3/5 = **0,875 / 1,0 / 1,0**,
MRR@5 = **1,0**, metadata violations **0**. Это воспроизведение небольшой
development оценки, не новая held-out оценка качества ответов.

| Windows замер, без Gemini | Значение |
| --- | ---: |
| Первый dense-результат: свежий процесс после входа в скрипт, включая imports/index | 15,19 s |
| Из него первый search с ленивой E5-загрузкой | 12,83 s |
| Warm, медиана ранжируемых вопросов | 16,12 ms |
| Warm, все вопросы: median / p95 | 0,018 / 16,79 ms |
| Peak working set процесса retrieval | 1 313 021 952 байта (~1,22 GiB) |
| Установленная Windows venv, включая тестовые зависимости | 1 566 847 964 байта (~1,46 GiB) |
| E5 каталог вместе с provenance/служебными файлами | 493 303 196 байт |
| Индекс | 169 575 байт |

Один свежий Python process, OS cache не очищался; 5 повторов на каждый запрос
для warm statistics, p95 по nearest rank. Медиана всех запросов включает
дешёвые отказы без ранжирования. Peak получен из Windows `PeakWorkingSet64`,
не Linux RSS, не суммарная память Streamlit+ML/NLP+E5. Сумма файлов venv +
snapshot + индекс + модели — ~1,92 GiB; это не cloud disk benchmark.

| Workflow | Свидетельство |
| --- | --- |
| Hotel Price Prediction | Реальный исходный XGBoost + ICP; UI callbacks для всех 5 стран |
| Sentiment Analysis | Реальная исходная joblib; UI callbacks дают ожидаемый positive label; проверены invalid inputs |
| Travel & Regulations | Реальные E5/SQLite + mock LLM; callback вернул citation из применимой записи; injection отказ без generation |
| Combined ML + RAG | Реальный XGBoost и тот же E5/индекс + mock LLM; цена и проверенная citation в одном результате; прежний тест сохраняет цену при отказе RAG |

[Новый интеграционный тест](../tests/test_phase12_pipeline.py) фиксирует дату
аудита только в тесте; application date checks не изменены. Полный pytest:
**441 passed, 1 skipped, 4 ожидаемых предупреждения об ML-экстраполяции,
37,61 s**. Пропущен pinned Qwen tokenizer test; токенизатор не скачивался.
`node tests/ui_request_lifecycle.mjs` прошёл. Браузерный E2E и live LM Studio
не выполнялись.

## Linux: что подтверждено

Для [Linux-профиля](../requirements-cloud.txt) прошёл pip **cross-target dry-run**
на Windows: `--ignore-installed --only-binary=:all: --no-cache-dir`, CPython
3.12/cp312, Linux x86_64 с целевым минимумом glibc 2.28 (теги manylinux 2.28–2.17 и
legacy aliases). Выбрались Torch CPU и XGBoost CPU, CUDA-пакетов нет; временно
загруженные wheels не устанавливались. Это проверка разрешения версий и
wheel tags, а не выполнения Linux: platform markers могут вычисляться по
host Windows (например, в плане присутствует colorama). WSL list не показал
установленного дистрибутива; Docker не найден. Второе окружение не создавалось.

Остаются native Linux resolve с полным lock, `pip check`, загрузка доверенных
joblib и сравнение признаков, цен, классов и confidence с этим Windows runtime,
подготовка Linux индекса с тем же lock и проверка retrieval parity. Не считать
`xgboost-cpu` автоматически совместимым с Windows pickle. Лимит RAM и timeouts
Streamlit Community Cloud для совмещённой нагрузки не проверены.

## Ручной real Gemini E2E (не запускался)

Только из доверенной локальной сессии, с проектом **Free Tier без billing**,
после проверки прав на передачу используемых аннотаций и только с вымышленным
профилем без личных данных. Ключ настраивает владелец отдельно в окружении или
локальных Streamlit Secrets; не включать его в команду, вывод или скриншот.

```powershell
$env:RAG_PROVIDER = 'gemini'
$env:GEMINI_MODEL = 'gemini-3.5-flash-lite'
$env:HF_HUB_OFFLINE = '1'
./.venv/Scripts/python.exe -X utf8 -m rag.cli verify
./.venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1
```

После успешного verify открыть локальное приложение. В Travel & Regulations
выбрать Kyrgyzstan, USA, English и отправить **один** запрос:
`Which passport conditions does the e-Visa application FAQ describe?`
Не вводить персональные данные или даты за пределами проверенного окна.
Ожидать применимую citation к e-Visa application, без подмены правил въезда.
Этот submit требует 0–4 outbound вызова: count + generate, максимум один
структурный repair; SDK не повторяет HTTP автоматически. На billing/429/504
остановиться без повторного submit. Если freshness gate откажет, не подменять
дату. Записать статус, число вызовов, длительности и валидность цитаты —
без prompt, ответа провайдера или credentials. Блокировка Travel не должна
влиять на ML/NLP; Combined уже покрыт offline тестом.

## Лицензии и доставка

Проверка источников — не разрешение на публикацию. См.
[реестр лицензий](./dataset_cards/licensing_summary.md) и
[реестр официальных источников](../documents/source_registry.json).

| Актив | Условия для частного и публичного облака |
| --- | --- |
| Hotel Booking Demand / XGBoost | [Статья](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) CC BY 4.0. Подтвердить происхождение именно использованного CSV, применимость условий к артефакту и атрибуцию. Не публиковать raw CSV или joblib без согласования. |
| TripAdvisor / sentiment joblib | [Выпуск Zenodo](https://zenodo.org/records/1219899) документирован как CC BY-NC 4.0; условия Kaggle и цепочка прав на отзывы не подтверждены. Проверить разрешение на обучение, хранение, использование и передачу артефакта; бесплатный публичный сервис не автоматически некоммерческий. |
| E5 / ICP | E5 MIT по pinned HF metadata: сохранить notices. ICP CC BY 4.0 по карточке World Bank: сохранить атрибуцию, версию и оговорку об историческом индексе. |
| Корпус и индекс | EU-owned материалы — CC BY 4.0 с исключениями; национальные источники неоднородны. Проверить каждую сохраняемую цитату/выдержку и передачу текста Gemini. SQLite хранит текст и метаданные, поэтому не считать его безрисковым файлом одних embeddings. |

Даже закрытый учебный deploy означает передачу данных хостеру и, при RAG,
Google; приватность ссылки не снимает эти требования. [Условия Gemini Unpaid](https://aistudio.google.com/docs/terms#unpaid-services)
описывают использование отправленного контента для улучшения продуктов с
региональными оговорками. Не передавать чувствительные, конфиденциальные или
персональные данные; перед открытием внешней аудитории отдельно проверить
ограничения сервиса по пользователям и юрисдикциям.

**Предложение по провизионному каналу.** После разрешения правообладателей —
приватный immutable bundle в артефактном хранилище с минимальным read-only
доступом для хоста. Вне bundle закрепить SHA-256 manifest, commit, lock,
версию corpus и publisher; скачать в staging, проверить архив и каждый файл,
запретить symlinks/лишние файлы, активировать проверенный release атомарно.
Не unpickle до проверки. ML/NLP остаются в ignored runtime paths, E5/index
загружаются локально и не пересобираются на старте. Не печатать signed URLs,
не размещать бинарники в публичном Git/Release и не класть ключи в архив.
Пока не подтверждён бесплатный приватный способ доставки в Community Cloud,
оставить локальный запуск.

**Предложение по защите квоты.** Начать с allowlisted private pilot. Применять
лимиты на сервере до E5/API: аутентифицированный пользователь, bounded queue,
одно активное выполнение на пользователя и лимит по проекту на RPM/TPM/RPD.
В quota budget учитывать countTokens и максимум один repair; отклонять запрос
при отсутствии остатка. Process lock сериализует generation, но квоту не
защищает и не ограничивает ожидание. Для нескольких процессов нужны общие
атомарные счётчики; при 429 — cooldown, без автоматического retry. Метрики:
счётчики запросов, ошибок, latency и token usage без вопросов/ответов.
ML/NLP не потребляют Gemini quota и должны оставаться доступны при исчерпании.
Числовые лимиты выбрать по [квоте конкретного проекта](https://aistudio.google.com/docs/rate-limits),
не по чужим Free Tier цифрам. Это проект мер, не реализованный rate limiter.

Git diff check прошёл. Commit, push, deployment, retraining и публикация
артефактов не выполнялись. Остановка после локальной и cross-target проверки.
