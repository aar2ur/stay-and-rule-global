# Phase 3 — измеренные размеры и время

Замеры выполнены 02.12.2026 на Windows/Python 3.12.10, CPU, four torch threads. Все значения относятся к фактическому запуску, без обещания такой же скорости на другом ПК.

| Показатель | Значение |
| --- | ---: |
| Все файлы модели | 493,292,828 bytes |
| Safetensors weights | 470,641,600 bytes |
| Индекс с manifest | 169,575 bytes |
| Encoder load с проверкой hashes | 18.184 s |
| Первое кодирование двух queries | 46.603 ms |
| Сборка 24 chunks и embeddings | 2.641 s |
| Sampled peak process RSS | 1,334,194,176 bytes |
| RSS до загрузки encoder | 179,851,264 bytes |
| Max absolute repeat embedding difference | 0.0 |

| Метод | Cold новый process, s | Warm median нормативных queries, ms | Warm p95 всех queries, ms |
| --- | ---: | ---: | ---: |
| tfidf | 2.341 | 1.411 | 1.610 |
| dense | 16.684 | 31.845 | 34.580 |

Cold включает запуск Python и загрузку зависимостей, weights/index, первую query и завершение. Filesystem cache не очищался. Warm: три повтора каждого из десяти development вопросов, шесть идут через короткие policy/documentary gates. Memory: sampled RSS главного процесса каждые 20 ms; cold workers измерены отдельно в JSON. Сборка выполнена на новом каталоге; повторная сборка дала те же vector/SQLite/manifest bytes.

[Методика, метрики и ограничения](./rag_phase3.md); [исходные измерения](./rag_phase3_development.json).
