# Phase 4 — реальные замеры

Данные последнего standalone smoke: уже существующий GGUF, реальный LM Studio API, короткие synthetic prompts; final set не использовался.

| Измерение | Результат |
| --- | ---: |
| GGUF bytes | 2,497,280,448 |
| Model reload wall time | 2.531 s |
| First English completion после reload | 0.499 s |
| Cold reload + first English completion | 3.029 s |
| Warm English, median 3 requests | 0.446 s |
| Russian completion | 0.642 s |
| Exact READY instruction | 0.087 s |
| Schema-constrained JSON | 0.316 s |
| E5 load while LM Studio loaded | 43.067 s |
| E5 calls overlapping generation | 10/10 |
| Concurrent generation | 1.476 s |
| Concurrent E5 median / max | 27.322 / 698.821 ms |
| Peak global GPU used / min free | 2832 / 1131 MiB |
| Peak Python RSS | 1,296,891,904 bytes |
| Peak sum LM-named process RSS | 3,560,255,488 bytes |
| Min system available RAM | 1,168,330,752 bytes |
| Resource samples / median interval | 59 / 1.065 s |

Latency включает model discovery preflight + nonstream completion round-trip. Cold включает explicit reload command; OS disk cache не очищался, Python startup и предыдущий unload в cold sum не входят. Warm English возвращал короткий ответ, около 22 completion tokens; сравнивать его напрямую с длинным русским ответом некорректно. Не измерялись streaming time-to-first-token или чистая decoder throughput.

Resource polling ждёт 0.25 s после опроса, но сам nvidia-smi/process enumeration тоже занимает время. Приведён измеренный интервал, не предположенные 4 Hz. Пики между samples могут быть пропущены. GPU memory глобальная, RSS working sets могут включать общие страницы, поэтому суммы не являются точным model-private footprint. Доступная RAM зависит от других приложений.

Первый exploratory run тоже прошёл, но показал 472 821 760 bytes available RAM (~451 MiB) и E5 load 54.81 s. Это важное ограничение headroom, даже если повторный прогон дал больше свободной памяти. [Выбор контекста и меньший кандидат](./rag_phase4.md).
