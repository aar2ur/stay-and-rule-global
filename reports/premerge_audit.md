# Phase 6 — финальный аудит NLP и Streamlit перед merge

Аудит выполнен 2 декабря 2026 года только в `stay-and-rule-review`, ветка `review/nlp-streamlit`. Продуктовый код и зависимости на этом этапе не изменялись. Обучение на датасетах не запускалось; штатные pytest fit-тесты используют небольшие синтетические данные во временных папках.

## Вывод и границы готовности

Функциональных блокеров для этого NLP/Streamlit изменения не выявлено. Локальная рабочая версия готова к фиксации и командному review с перечисленными ограничениями. **Текущий удалённый PR #1 нельзя считать содержащим эти исправления:** review-ветка пока указывает на исходный commit Сабыра, изменения Phases 2–6 ещё не закоммичены и не опубликованы. До merge нужны точный staging, review commit, публикация согласованной review-ветки, повторная проверка актуального main и одобрение команды.

Это не завершённый MVP всего приложения: RAG и объединённый ответ ML+RAG остаются отдельной работой. Текущая международная оценка цены — историческая эвристика, независимая валидация реальными ценами отложена.

## Реальные browser E2E

Использован интегрированный браузер VS Code: Chromium 150 / Electron 43 на Windows. Приложение запущено на 127.0.0.1:8501; missing/corrupt сценарии — на отдельной копии на порту 8502 в ignored `data/processed/phase6-browser-w3zmxpcf`. Оригинальные модели не переименовывались, не повреждались и не перезаписывались.

Полные фактические результаты и точные входы: [browser_e2e_phase6.json](./browser_e2e_phase6.json). Это browser E2E, отдельно от pytest и от сообщённых пользователем ручных проверок.

| Проверка агентом в браузере | Результат |
| --- | --- |
| Portugal, Kyrgyzstan, Turkey, France, Thailand | Успешный inference, база/поправка показаны, кнопки восстановлены |
| Пустой отзыв | Сообщение ввода, карточка результата скрыта |
| Positive / negative / gibberish / кириллица | Ожидаемые label, abstention и языковое предупреждение |
| `lead_time=-1` | HTML-валидация не отправляет запрос |
| Некорректный booking при временно отключённой HTML-валидации | Серверная input error, кнопка восстановлена |
| Исправление booking после ошибки | Следующий запрос успешен |
| Viewport 390×844 | Обе вкладки и controls без горизонтального overflow; sentiment submit успешен |
| Отсутствующие ML/NLP-артефакты на копии | Понятное сообщение, приложение и кнопки работают |
| Повреждённые ML/NLP-артефакты на копии | Понятное сообщение, приложение и кнопки работают |
| Восстановление доверенных моделей на копии | Следующие запросы обоих модулей успешны без перезапуска сервера |
| Повторные submit и tab switching | Отдельные ID, результаты доступны, кнопки работают |
| Два немедленных DOM submit events | Pending guard сохранил один ID; переключение вкладок не потеряло ответ |

Для City Hotel, BB, 15 июля 2027, lead_time=30, один будний день, двое взрослых UI показал базу 113,65 EUR; скорректированные значения: Portugal 113,65, Kyrgyzstan 60,86, Turkey 83,42, France 190,73, Thailand 50,37 EUR. Это проверка вывода и интеграции, не валидация точности цен.

Ручные проверки пользователя из задания отдельно включают abstention нейтрального примера; точный текст не предоставлен, независимое воспроизведение именно этого примера не заявляется. Не выполнялись реальные мобильные устройства, Safari/Firefox, browser network-disconnect/timeout или многопользовательская нагрузка. Sync/async send errors и таймаут покрыты отдельным JavaScript unit-тестом, а не выдаются за browser E2E.

## Git: две базы сравнения

`git ls-remote` подтвердил актуальность refs без fetch и изменения refs:

- `origin/main`: `86d45cb8a77f6fa41f158131140fddcd08dbfe7b`.
- `origin/sa6yxcx/nlp-streamlit-handoff`: `dc2318fd86ec820f672af86b928cd8254e36250b`.
- HEAD review-ветки: тот же `dc2318f`; исходный вклад Сабыра сохраняется отдельным commit.

Сравнение с main включает исходные UI, NLP training/inference, EDA, vendor assets и последующие незакоммиченные исправления/доказательства. Сравнение с веткой Сабыра показывает validation до загрузки, контракт доверенного model loading, восстановление запросов, тесты, consolidation Dataset Card, application snapshot и Colab evidence. Untracked файлы включены в аудит отдельно: обычный `git diff` их не показывает.

12 защищённых ML-текстовых файлов совпали с origin/main после нормализации CRLF/LF: ML implementation, country index, metadata, frozen lock, ML notebooks и основные ML-отчёты. `nlp/train_sentiment.py` не изменён относительно Сабыра. AST `clean_review` и констант разметки, контактных шаблонов, language heuristic и minimum features не изменён. Новый input helper сохраняет прежний порядок очистки/отказов; loader лишь проверяет артефакт. Новых моделей или training defaults нет.

| Защищённый локальный артефакт | SHA-256 |
| --- | --- |
| XGBoost | `896a7b0c20f3c6c9ac7886b072c9062af09949f38d5283944432502d2f26f23f` |
| NLP | `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586` |

Colab evidence сохраняет точное совпадение шести агрегированных метрик и различие SHA-256 сериализованной Colab-модели. [Свидетельства Colab](./nlp_colab_execution_evidence.md) и выполненный notebook не изменялись этим аудитом. Изменение бинарных весов из равенства метрик не выводится.

Оригинальный `notebooks/nlp_colab_results.zip` в момент итоговой проверки Phase 6 отсутствует в worktree; его расположение за пределами worktree не устанавливалось. Поэтому повторная CRC/полная checksum-проверка ZIP на этом этапе не заявляется. Сохранены результаты такой проверки Phase 4, исходные извлечённые свидетельства и выполненный notebook; они проверены доступными тестами. Это не блокер исходного кода, но владелец архива должен сохранить его для повторного полного аудита.

## Документация, лицензии и безопасность

Проверены relative Markdown links, Dataset Card, отчёты и инструкции. Zenodo CC BY-NC 4.0 и публичная атрибуция сохранены; отдельная лицензия Kaggle по-прежнему не заявлена как подтверждённая. Отчётные synthetic examples и aggregate statistics не выдаются за raw reviews. Локальный и Colab эксперимент разделены. Исторический local preflight с `hosted_colab_executed=false` сохранён как историческая запись, актуальный hosted run описан отдельно.

Лицензии UI assets сохранены: HeroUI Apache-2.0, Inter SIL OFL 1.1, Solar CC BY 4.0 с атрибуцией в vendor NOTICE. WOFF2 и PNG — допустимые UI/evidence assets, не model weights. Known credential patterns в предлагаемом change set не обнаружены; это ограниченная проверка, а не гарантия отсутствия любых секретов. По предыдущему аудиту outputs Colab содержат агрегаты, synthetic examples и технические UUID, без обнаруженных пользовательских данных.

Точный staging manifest: [premerge_staging.txt](./premerge_staging.txt). Он включает только review delta относительно HEAD, в том числе удаление дублирующей карточки. Исходные уже закоммиченные файлы Сабыра не требуется повторно stage. Raw CSV, joblib, ZIP, venv, caches и fixture не входят в список; игнорирование проверено. Рекомендуется не использовать `git add .`.

## Будущие улучшения — не реализованы

- Русский и multilingual sentiment: лицензированные размеченные данные, отдельные language/domain тесты и модельный эксперимент после согласования.
- Neutral: анализ ошибок и proxy labels, оценка per-class coverage, калибровка и сравнение методов на validation без использования test для подбора.
- Language/topic detection: полноценное определение языка, mixed-language и off-topic наборы; проверка ложных отказов.
- EN/RU localization: словари UI и переключение языка с согласованной терминологией, без смешения языка интерфейса и возможностей NLP.
- Независимая international price validation: сопоставимые дата/сезон/категория/booking/tax данные, проверка лицензии, отдельные ошибки heuristic adjustment.

## Рекомендуемые staging и commit — команды не выполнялись

После проверки командой и разрешения владельца изменений:

```powershell
$reviewPaths = Get-Content reports/premerge_staging.txt
git add --all -- $reviewPaths
git diff --cached --name-status
git diff --cached --stat
git diff --cached --check
```

Перед commit дополнительно проверить staged список на CSV/joblib/ZIP/venv/secrets и наличие только ожидаемых изменений. Для нового review commit рекомендуется сообщение:

```text
Harden NLP Streamlit integration and preserve reproducibility evidence
```

## Безопасная процедура merge — только рекомендация

1. Выполнить согласованный staging по manifest и review staged diff. Создать review commit на `review/nlp-streamlit`; не переписывать commit Сабыра и не работать в main-worktree.
2. Выполнить `git fetch origin` и проверить `git merge-base --is-ancestor origin/main HEAD`. Если main изменился и проверка не прошла, остановиться, согласовать обновление review-ветки и повторить проверки после разрешения конфликтов. Не применять force push.
3. После явного разрешения опубликовать **review-ветку**: `git push -u origin review/nlp-streamlit`.
4. Создать PR `review/nlp-streamlit → main`, связать с #1 как финальную проверенную замену. Это сохраняет исходную feature-ветку Сабыра. PR #1 с прежним remote tip не содержит локальные fixes; не merge его отдельно в неизменённом состоянии. Если команда предпочитает сохранить именно #1, перенос review commit в его source branch должен отдельно выполнить/разрешить владелец ветки.
5. Дождаться required checks и одобрения команды; убедиться, что новый PR содержит исходный вклад Сабыра и review fixes без артефактов. Merge через защищённый GitHub workflow, предпочтительно merge commit для сохранения истории. Локальный main-worktree этим аудитом не изменяется.

Ни staging, ни commit, merge, push или создание PR в Phase 6 не выполнялись. Окончательное разрешение merge принадлежит команде.

## Финальная автоматическая проверка

`python -m pytest -q -p no:cacheprovider`: **138 passed**, четыре ожидаемых OutOfDistributionWarning, **5,26 с**. `pip check`: No broken requirements found. `git diff --check` и `git diff --check origin/main`: без ошибок. Диагностика продуктового кода не изменялась; Python/Notebook syntax в итоговом diff отдельно проверен без исполнения notebooks.

Manifest содержит **42 точных пути**, включая удаляемую дублирующую Dataset Card. В нём нет CSV, joblib, ZIP, venv, caches или fixture. Локальные relative Markdown links проверены. Известные credential patterns не обнаружены. Перед будущим staging следует повторить эту проверку, если состав рабочей папки изменится.

Оба запущенных для аудита сервера остановлены после browser E2E; временная копия с тестовыми моделями остаётся только в ignored data/processed. Основные ML/NLP-артефакты и сохранённые notebooks подтверждены по SHA-256 после всех тестов.
