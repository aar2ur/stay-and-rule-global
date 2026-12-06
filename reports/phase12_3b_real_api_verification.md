# Phase 12.3B — Real Gemini API Verification

## Подтверждённый результат ручного запуска

Результаты ниже предоставлены и подтверждены владельцем проекта для Phase 12.4;
агент не повторял запросы. Это **реальный Gemini API на синтетических примерах**,
не полная оценка RAG или E5.

| Модель / сценарий | Результат | Генерация |
| --- | --- | ---: |
| Gemini 3.8 Flash — попытка 1 | Count прошёл; генерация HTTP 504 | 28 209 ms |
| Gemini 3.8 Flash — попытка 2 | Count прошёл; генерация HTTP 504 | 28 142 ms |
| Gemini 3.5 Flash-Lite — English grounded | validated=true | 2 989 ms |
| Gemini 3.5 Flash-Lite — Russian grounded | validated=true | 1 376 ms |
| Gemini 3.5 Flash-Lite — abstention | validated=true | 1 253 ms |

В обоих запусках 3.8 Flash скрипт остановился после двух API-вызовов.
Сообщённый count: 434 токена, `fits=true`, 515 ms. У 3.5 Flash-Lite успешны
все шесть вызовов (три count + три generation), thinking tokens = 0 во всех
генерациях, API-ошибок нет. Локальные negative controls для цитат и чисел прошли.
Другие token counts и отдельные count latencies для Lite не предоставлены.
Phase 12.4 меняет настраиваемый Gemini default на `gemini-3.5-flash-lite`.

## Исходная проверка в окружении агента

**Исходный статус до ручного запуска.** На ветке `feature/cloud-deployment` процесс агента
не получил непустой `GEMINI_API_KEY`; локальный файл Streamlit Secrets отсутствует.
Проверялось только наличие, значение не выводилось. Smoke завершился на
`missing_api_key` с **0 реальных запросов**. Доступ проекта к модели, остаток квоты,
реальные latency, token usage, JSON-ответы EN/RU и отказ не измерены.

## Конфигурация и Free Tier

[Конфигурация провайдера](../rag/provider_config.py) читает `RAG_PROVIDER=gemini`,
`GEMINI_API_KEY` и опциональный `GEMINI_MODEL` (исходный default `gemini-3.8-flash`).
Environment имеет приоритет над Streamlit Secrets. CLI использует только environment;
без выбора режима приложение по-прежнему использует LM Studio.

[Официальная таблица Google](https://aistudio.google.com/docs/pricing#gemini-3.8-flash)
указывает бесплатный Standard input/output для модели по умолчанию. Это не подтверждает
доступ конкретного проекта. Перед запуском проверьте в AI Studio, что ключ принадлежит
проекту **Free Tier без подключённого платного billing** и выбранная модель доступна бесплатно.
См. [документацию Google по billing](https://aistudio.google.com/docs/billing).
Если Google требует подключить billing или квота исчерпана, не продолжайте.

## Безопасный ручной запуск (PowerShell из корня проекта)

```powershell
$env:RAG_PROVIDER = 'gemini'
# При необходимости задайте GEMINI_MODEL только для проверенной Free Tier модели.
$smokeSecret = Read-Host 'Gemini API key from your Free Tier project' -AsSecureString
try {
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', $smokeSecret).Password
    ./.venv/Scripts/python.exe -X utf8 -m tools.gemini_smoke --confirm-free-tier
} finally {
    Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
    $smokeSecret.Dispose()
}
```

[Smoke CLI](../tools/gemini_smoke.py) использует существующие Gemini adapter, token counter,
схему, system prompt и валидатор. Три сценария: EN-цитата, RU-перевод с сохранением числа
и `insufficient_evidence` на вопрос об отсутствующем адресе. В Google отправляется только
синтетический пример про вымышленный музей. Для каждого сценария — один count и одна
генерация; максимум **шесть** попыток за запуск, без discovery calls, repair, retry или fallback.
CLI прекращает работу при первой ошибке, в том числе при 429 или отказе из-за billing.
Флаг подтверждает вашу проверку тарифа; сам CLI не определяет тариф по ключу.
Не перезапускайте smoke после отказа по billing или квоте.

Вывод: модель, этап, latency в миллисекундах, count/usage, итог валидации или
нормализованный код ошибки и суммарное число попыток. Ключ, исходные ответы и тела ошибок
не выводятся. Отсчёт попыток включает вызов, завершившийся ошибкой; при транспортном
сбое неизвестно, получил ли запрос сервер. Отрицательные проверки цитаты и числа локальны
и не расходуют квоту.

## Что проверено локально

| Проверка | Результат |
| --- | --- |
| Python 3.12.10: полный pytest | 431 passed, 10 skipped, 4 предупреждения об экстраполяции ML (18.41 s) |
| `node tests/ui_request_lifecycle.mjs` | PASS: sync/async ошибки, ID, устаревшие ответы, timeout и retry |
| Smoke без ключа | Негативные проверки цитаты и числа прошли; `missing_api_key`, 0 попыток |
| Smoke с подставным провайдером | Три сценария прошли с 6 подставными вызовами; на подставном 429 остановка после 1 вызова |
| Gemini adapter regressions | Mock SDK / HTTP: schema, usage, safety, quota/timeout и ошибки формата |

Пропуски pytest: 9 тестов реального E5 без весов и 1 тест отсутствующего Qwen tokenizer.
Это не end-to-end RAG: smoke не использует E5, индекс, реальный корпус или UI.
PyTorch не устанавливался; веса не скачивались. Модели и frozen datasets не изменялись.
Commit, push, deployment и оптимизация ресурсов не выполнялись.

Ручной smoke после исходной проверки зафиксирован в начале отчёта.
