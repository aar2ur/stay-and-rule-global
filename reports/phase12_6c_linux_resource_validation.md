# Phase 12.6C — совместимость с Linux и ресурсы

**Вывод:** Windows-проверки прошли. Нативный Linux, совместимость joblib при загрузке в Linux и потребление памяти в Linux **не проверены**. Статические признаки совместимости есть, но готовность Streamlit Community Cloud не подтверждена; [лицензионные блокеры](./phase12_6b1_blocker_resolution.md) остаются открытыми.

## Среда и статическая проверка

- Ветка `feature/cloud-deployment`. Пользователь сообщил, что Ubuntu удалена. `wsl --list --verbose` в доступной среде вернул `Wsl/E_ACCESSDENIED` (это не доказательство пустого списка); Docker/Podman не найдены через PATH. Ubuntu, WSL-дистрибутивы, Docker и зависимости не устанавливались; Windows-окружение не изменялось.
- [Linux-профиль](../requirements-cloud.txt) — набор прямых пинов, не полный lock. Подтверждён [CPU wheel PyTorch](https://download-r2.pytorch.org/whl/cpu/torch/) `2.15.0+cpu`, CPython 3.12, x86_64, manylinux 2.28; [индекс PyPI xgboost-cpu](https://pypi.org/simple/xgboost-cpu/) публикует Linux wheels. Для остального графа использовано существующее свидетельство [Phase 12.5](./phase12_5_testing_validation.md): успешный **cross-target pip dry-run на Windows**, не нативный resolver, в частности platform markers могут различаться. Повторного скачивания wheels не было. В этой фазе статическая проверка пинов сопоставила все 16 остальных прямых зависимостей с уже установленными Windows-версиями; все совпали. `pip check` прошёл для Windows, не для Linux.
- Windows PyTorch `2.15.0+cpu`: `torch.version.cuda=None`, `cuda.is_available()=False`. В Windows стоит обычный `xgboost 3.4.1`, сборка поддерживает CUDA, но загруженный артефакт сообщает `device=cpu`; фактический тест шёл на CPU. Это не тест загрузки с Linux-сборкой `xgboost-cpu==3.4.1`. Не устанавливать оба варианта XGBoost в один runtime (общее пространство `xgboost`).
- Linux-риски: зависимость колёс от x86_64/glibc, разрешение транзитивных пинов, сквозная совместимость sklearn/joblib и XGBoost-сериализации. Совпадающая версия не доказывает паритет. На Linux проверить загрузку обоих доверенных файлов, те же входы, метки/уверенность и допуск на числовые расхождения; для E5 сравнить ранжирование, scope и ссылки, а не требовать идентичности новых float-векторов по байтам без измерения.
- Оценка будущего диска, не Linux-замер: предыдущий Windows venv занимал ~1,46 GiB с тестовыми зависимостями, E5 ~0,46 GiB, всё вместе ~1,92 GiB. Для чистого Linux-разрешения, установки, E5 и временной подготовки разумно планировать **не менее 4 GiB свободного места**, затем измерить факт. Это запас, не прогноз installed size и не запрос на установку.

## Целостность и рабочие сценарии

| Проверка | Результат Windows |
| --- | --- |
| Артефакты | SHA-256 XGBoost `896a7b0c20f3c6c9ac7886b072c9062af09949f38d5283944432502d2f26f23f`; NLP `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586`; E5 safetensors `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`. Совпали с прежними доверенными значениями. |
| E5 и индекс | `rag.cli verify` прошёл: 24 × 384, float32, L2, pinned E5 `614241f622f53c4eeff9890bdc4f31cfecc418b3`; frozen corpus и хеши SQLite/векторов совпали. Офлайн E5 загрузил существующий snapshot и реально ранжировал; индекс не перестраивался. |
| Accommodation / Sentiment | Реальные исходные joblib и обработчики приложения. ML проверен для пяти стран в существующих тестах; измерение — Кыргызстан. В измерении NLP получил три тестовых отзыва, принял два, один отклонил. |
| Travel / Combined | Реальные E5 и индекс, реальные callback, локальная заглушка структурированной генерации; ответ с проверенной цитатой и, в Combined, с ценой. Клиент Gemini не использовался. |
| Отказ и восстановление | [Тесты NLP](../tests/test_sentiment.py) используют временные отсутствующие/битые файлы; [UI](../tests/test_app.py) проверяет отсутствие/ошибку ML, очистку ошибки и повторный удачный вызов NLP, сохранение цены при сбое RAG. [Тесты индекса](../tests/test_rag_retrieval.py) проверяют отказ на недостающем/битом файле. [Тесты Gemini](../tests/test_gemini.py) подставляют 429/504, ошибки и границы повтора; JS проверяет timeout, повтор и устаревший ответ. Это не перезапуск хоста после подмены файла и не live outage. |
| Полная регрессия | **490 прошли, 1 пропущен**, 60,43 с; 4 известных предупреждения экстраполяции ML. Пропущен тест отсутствующего закреплённого Qwen tokenizer. Node lifecycle: 1 прошёл; `pip check` и `git diff --check` прошли. |

## Windows: все три ресурса в одном процессе

Три свежих процесса Python 3.12.10. `Streamlit AppTest.from_file(...).run()` запускал точку входа Streamlit и регистрацию компонента; затем вызывались настоящие callback через [тестовый адаптер](../tests/test_app.py). Загрузка и кэш ML/NLP не подменялись; RAG-сервис использовал реальный индекс, ленивый E5 и [MockClient](../tests/test_grounded.py), с датой оценки в проверенном окне. Порядок: цена → пакет отзывов → Travel → Combined → по 15 прогретых запросов каждого вида на процесс. В каждом процессе проверено повторное использование тех же экземпляров ML/NLP/E5; они удерживались одновременно. Память — счётчики Windows `GetProcessMemoryInfo` (working set, peak working set, private commit); MiB = 2²⁰ байт. Снимок после последнего прогретого вызова плюс peak от старта процесса. Дисковый кэш ОС не очищался; первая серия шла с параллельной регрессией, что могло повысить время. Это полный **workload приложения** в AppTest, **не** замер живого HTTP/WebSocket-сервера, браузера, параллельной нагрузки или Linux cgroup.

| Измерение | Диапазон по трём процессам |
| --- | ---: |
| Запуск приложения до готовности AppTest, включая import Streamlit | 2,05–2,29 с |
| Working set сразу после готовности приложения | 188,9–189,2 MiB |
| Первый ML callback | 167–1 471 мс |
| Первый пакет NLP после ML | 142–233 мс |
| Первый Travel / ленивый E5 после ML и NLP | 16,88–19,39 с |
| Первый Combined после загрузки всех моделей | 58,36–63,45 мс |
| Working set после 60 прогретых вызовов, ML + NLP + E5 | **1 383,9–1 384,8 MiB** (~1,35 GiB) |
| Peak working set процесса | **1 424,3–1 428,5 MiB** (~1,39 GiB) |
| Private commit после всех вызовов | **2 402,5–2 404,0 MiB** (~2,35 GiB), не RSS |

| Прогретый callback | Диапазон медиан, мс | Диапазон p95, мс |
| --- | ---: | ---: |
| Accommodation | 11,39–12,68 | 12,78–17,80 |
| Sentiment, 3 отзыва | 3,91–6,26 | 4,41–7,58 |
| Travel, mock generation | 35,65–37,33 | 43,59–55,69 |
| Combined, mock generation | 52,40–55,44 | 55,49–59,83 |

p95 — nearest rank отдельно для 15 измерений в каждом процессе; это максимум малой выборки, не гарантированная задержка. Время HTTP, сетевой Gemini, чистое скачивание и восстановление после eviction не включены. [Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits) приводит приблизительные значения на февраль 2024: память 690 MB–2,7 GB, до 2 CPU, до 50 GB хранения, с возможностью изменения. Windows peak превышает нижний ориентир. Запас до верхнего нельзя выводить из этих данных: метрики разных ОС не эквивалентны, верхнее значение не гарантировано. Для принятия решения измерить Linux RSS и cgroup peak с холодным стартом, заполненными тремя кэшами, несколькими сессиями и перезапуском; отдельно измерить реальный сервер, throttling и задержку загрузки.

## Рекомендованная конфигурация Community Cloud (не применена)

В будущей утверждённой release-конфигурации использовать **один распознаваемый production `requirements.txt`** с CPU-профилем и проверенным нативным lock. Если entrypoint остаётся корневым `app.py`, этот файл должен быть в корне. Нынешний [корневой файл](../requirements.txt) включает notebook/dev и обычный XGBoost; имя `requirements-cloud.txt` не выбирается автоматически. Не оставлять конкурирующий поддерживаемый lock у entrypoint: [правила выбора зависимостей Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies). Выбрать Python **3.12** в [Advanced settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy#optional-configure-secrets-and-python-version). `packages.txt` добавлять только при подтверждённой системной зависимости, не наугад. Без CUDA, notebook/train или тестовых пакетов в production. Доставка артефактов, права, secrets и бюджет Gemini остаются отдельными условиями.

## Предложение: GitHub Actions Ubuntu, неактивный шаблон

Ниже только текст в отчёте, **не** файл в `.github/workflows`. Предложенный первый hosted-прогон проверяет нативное разрешение, установку, CPU и выбранные тесты с заглушками/временными синтетическими данными; не скачивает E5, не загружает обученные артефакты и не сохраняет CI artifacts. GitHub требует наличия определения `workflow_dispatch` на default branch для ручного запуска ([документация](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_dispatch)); это не разрешение копировать, коммитить или запускать его сейчас. Сверить версии/пины экшенов при утверждении. Выполнение этого минимального job не может сертифицировать четыре сценария с реальными артефактами на Linux.

```yaml
name: Ubuntu CPU compatibility (proposal)
on:
  workflow_dispatch:
permissions:
  contents: read
jobs:
  cpu-runtime:
    runs-on: ubuntu-24.04
    timeout-minutes: 20
    env:
      HF_HUB_OFFLINE: "1"
      TRANSFORMERS_OFFLINE: "1"
      PIP_NO_CACHE_DIR: "1"
      STREAMLIT_BROWSER_GATHER_USAGE_STATS: "false"
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
          lfs: false
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: |
          df -h .
          ldd --version
          python -m pip install --only-binary=:all: -r requirements-cloud.txt pytest==9.2.0
          python -m pip check
      - name: Check CPU runtime and imports
        run: |
          python - <<'PY'
          import importlib.metadata as metadata
          import platform
          import app
          import torch
          import xgboost

          assert platform.system() == "Linux" and platform.machine() == "x86_64"
          assert torch.version.cuda is None and not torch.cuda.is_available()
          assert metadata.version("xgboost-cpu") == "3.4.1"
          assert not xgboost.build_info()["USE_CUDA"]
          names = {d.metadata["Name"].lower().replace("_", "-") for d in metadata.distributions()}
          assert "xgboost" not in names
          assert not any(n.startswith(("nvidia-", "cuda-")) for n in names)
          print(platform.platform(), torch.__version__, xgboost.__version__)
          PY
      - name: Mocked workflow guards and temporary-file fault tests
        run: |
          python -m pytest -q -rs tests/test_grounded.py tests/test_rag_retrieval.py \
            tests/test_sentiment.py tests/test_multi_review_sentiment.py tests/test_gemini.py \
            -k 'not combined_retains_real_ml_on_gemini_failure'
          node --test tests/ui_request_lifecycle.mjs
```

**Остаётся отдельный закрытый Linux-прогон после одобрения.** На утверждённом Linux-хосте с законно предоставленными проверенными файлами: `rag.cli verify`, импорт двух joblib + baseline parity, реальный E5 offline, полный pytest и те же callback/браузерные измерения с mock generation. Зафиксировать peak Linux RSS/cgroup и дисковый расход, прогнать восстановление после недоступности провайдера/артефактов. Ни этот прогон, ни установка/выгрузка, ни deployment не выполнялись.
