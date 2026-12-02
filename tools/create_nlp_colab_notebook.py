"""Generate the output-free NLP notebook; all training stays in the source module."""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "nlp_experiments_colab.ipynb"


def build_notebook() -> dict:
    cells = []

    def cell(kind, source):
        value = {"cell_type": kind, "metadata": {}, "id": f"nlp-colab-{len(cells):02d}",
                 "source": textwrap.dedent(source).strip() + "\n"}
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        cells.append(value)

    def md(source):
        cell("markdown", source)

    def code(source):
        cell("code", source)

    md('''
    # Stay & Rule Global — воспроизводимый NLP-эксперимент в Google Colab

    ## 1. Цель проекта
    Классифицируем англоязычные отзывы об отелях как negative, neutral или positive.
    Сравниваем baseline самого частого класса с TF-IDF + LogisticRegression.
    Macro-F1 даёт каждому классу одинаковый вес; accuracy показывает общую долю верных ответов.
    Настройки, очистка, seed 42 и протокол выбора порога взяты из проверенной реализации.
    В ноутбуке нет заранее выполненных ячеек или выдуманных результатов Colab.

    **Как начать:** загрузите этот ipynb через File → Upload notebook в Colab, выберите CPU.
    Локально выполните `python tools/prepare_nlp_colab.py` и загрузите созданный
    `data/processed/nlp_colab_source.zip`, когда следующая ячейка запросит архив.
    Затем Runtime → Run all. Приватный GitHub, токены и готовые модели не нужны.
    Используйте только собственный доверенный архив: Python-исходники исполняются.
    Архив не содержит датасет или модели; каждый запуск создаёт отдельную папку.
    ''')
    code('''
    import hashlib
    import html
    import io
    import json
    import os
    import platform
    import subprocess
    import sys
    import tempfile
    import time
    import urllib.request
    import venv
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    from IPython.display import HTML, Image, Markdown, display

    try:
        from google.colab import files as colab_files
    except ImportError:
        colab_files = None

    bundle_path = os.environ.get("STAY_RULE_NLP_BUNDLE")
    if bundle_path:
        bundle_bytes = Path(bundle_path).read_bytes()
    elif colab_files is not None:
        uploaded = colab_files.upload()
        if len(uploaded) != 1:
            raise ValueError("Upload exactly one nlp_colab_source.zip archive.")
        bundle_bytes = next(iter(uploaded.values()))
    else:
        raise RuntimeError("Set STAY_RULE_NLP_BUNDLE to a trusted source ZIP for local verification.")

    required = {
        "nlp/sentiment.py", "nlp/train_sentiment.py", "reports/nlp_experiment.json",
        "reports/nlp_experiment.md", "reports/dataset_cards/tripadvisor_hotel_reviews.md",
        "requirements-nlp-colab.txt", "requirements-app-lock.txt",
    }
    parent = "/content" if colab_files else os.environ.get("STAY_RULE_NLP_WORK_PARENT")
    WORK = Path(tempfile.mkdtemp(prefix="stay-rule-nlp-", dir=parent))
    with ZipFile(io.BytesIO(bundle_bytes)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != required | {"manifest.json"}:
            raise ValueError("Archive must contain exactly the documented source files and manifest.")
        if sum(item.file_size for item in archive.infolist()) > 5_000_000:
            raise ValueError("Source archive unexpectedly large.")
        manifest = json.loads(archive.read("manifest.json"))
        if set(manifest) != required:
            raise ValueError("Incomplete source manifest.")
        for name in sorted(required):
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != manifest[name]:
                raise ValueError(f"Source checksum mismatch: {name}")
            target = WORK / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    for name in ["data/raw", "models", "results"]:
        (WORK / name).mkdir(parents=True, exist_ok=True)
    reference = json.loads((WORK / "reports/nlp_experiment.json").read_text())
    bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
    print("Workspace:", WORK)
    print("Source archive SHA-256:", bundle_sha256)
    print("Verified source files:", sorted(manifest))
    ''')
    md('''
    ## 2. Окружение и версии зависимостей
    Полный Windows application lock содержит Streamlit, XGBoost и Windows-пакеты;
    устанавливать его в Colab целиком не нужно. `requirements-nlp-colab.txt` фиксирует
    тот же вычислительный NLP-стек и matplotlib для графиков. Транзитивные версии
    фиксируются в итоговом snapshot этого запуска.

    Отдельный venv не меняет библиотеки ядра Colab. Все вычисления модели выполняются
    отдельным интерпретатором; ядро только показывает результаты. Перезапуск ядра не нужен.
    Используется [pip --python](https://pip.pypa.io/en/stable/topics/python-option/),
    поэтому системный ensurepip не требуется. Если для Python этого runtime нет wheel
    закреплённой версии, установка остановится. Не подменяйте версии молча: сохраните ошибку.
    ''')
    code('''
    setup_started = time.perf_counter()
    verified_python = os.environ.get("STAY_RULE_NLP_PYTHON")
    if verified_python:
        # Local verification only; hosted Colab uses a fresh isolated environment.
        PYTHON = Path(verified_python).resolve()
    else:
        ENV = WORK / ".venv"
        venv.EnvBuilder(with_pip=False, system_site_packages=False).create(ENV)
        PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run([
            sys.executable, "-m", "pip", "--python", str(PYTHON), "install",
            "--only-binary=:all:", "-r", str(WORK / "requirements-nlp-colab.txt"),
        ], check=True)

    worker_env = os.environ.copy()
    worker_env.pop("PYTHONPATH", None)
    worker_env["PYTHONIOENCODING"] = "utf-8"
    worker_env["MPLBACKEND"] = "Agg"

    def worker(source, payload=None):
        completed = subprocess.run(
            [str(PYTHON), "-c", source], cwd=WORK, env=worker_env,
            input=json.dumps(payload) if payload is not None else None,
            capture_output=True, text=True, encoding="utf-8",
        )
        if completed.stderr:
            print(completed.stderr)
        if completed.returncode:
            raise RuntimeError(completed.stdout + completed.stderr)
        return completed.stdout

    print(worker("""
    import importlib.metadata as m, json, platform
    from pathlib import Path
    expected = dict(line.split('==') for line in Path('requirements-nlp-colab.txt').read_text().splitlines()
                    if line.strip() and not line.startswith('#'))
    installed = {name:m.version(name) for name in expected}
    assert installed == expected, (installed, expected)
    Path('results/environment.json').write_text(json.dumps({
        'python': platform.python_version(), 'platform': platform.platform(), 'core_packages':installed,
        'all_packages':dict(sorted((d.metadata['Name'], d.version) for d in m.distributions()))
    }, indent=2))
    print(json.dumps(installed, indent=2))
    """))
    pip_command = [sys.executable, "-m", "pip", "--python", str(PYTHON)]
    subprocess.run([*pip_command, "check"], check=True)
    frozen = subprocess.check_output([*pip_command, "freeze", "--all"], text=True)
    (WORK / "results/requirements-runtime.txt").write_text(frozen, encoding="utf-8")
    setup_seconds = time.perf_counter() - setup_started
    print("Setup seconds:", setup_seconds)
    ''')
    md('''
    ## 3. Загрузка датасета Zenodo
    Загружаем только `b.csv` записи 1219899, примерно 15 МБ. API сообщает опубликованный MD5.
    При недоступности API/скачивания загрузите официальный b.csv вручную и измените
    `manual_dataset_upload` на True. Проверка закреплённых MD5 и SHA-256 остаётся обязательной.
    Локальная проверка может использовать STAY_RULE_NLP_DATASET; исходный файл копируется.
    ''')
    code('''
    manual_dataset_upload = False  # @param {type:"boolean"}
    download_started = time.perf_counter()
    expected_md5 = reference["dataset"]["md5"]
    expected_sha256 = reference["dataset"]["sha256"]
    record = None
    local_dataset = os.environ.get("STAY_RULE_NLP_DATASET")
    data_path = WORK / "data/raw/b.csv"
    if local_dataset:
        data_path.write_bytes(Path(local_dataset).read_bytes())
    elif manual_dataset_upload:
        if colab_files is None:
            raise RuntimeError("Manual upload requires Google Colab.")
        uploaded = colab_files.upload()
        if set(uploaded) != {"b.csv"}:
            raise ValueError("Upload only the official b.csv.")
        data_path.write_bytes(uploaded["b.csv"])
    else:
        with urllib.request.urlopen("https://zenodo.org/api/records/1219899", timeout=60) as response:
            record = json.load(response)
        file_info = next(item for item in record["files"] if item["key"] == "b.csv")
        assert file_info["checksum"] == "md5:" + expected_md5
        assert record["metadata"]["license"]["id"] == "cc-by-nc-4.0"
        with urllib.request.urlopen("https://zenodo.org/api/records/1219899/files/b.csv/content", timeout=120) as response:
            data_path.write_bytes(response.read())
        (WORK / "results/zenodo_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    download_seconds = time.perf_counter() - download_started
    print("Dataset ready for verification; no parsing has occurred.")
    ''')
    md('''
    ## 4. Проверка checksum до обработки
    MD5 сверяется с опубликованным значением, SHA-256 — с независимым локальным отчётом.
    Несовпадение останавливает эксперимент. При ручной загрузке текущие метаданные API
    не проверены: это явно отмечается в результатах.
    ''')
    code('''
    raw = data_path.read_bytes()
    dataset_evidence = {
        "bytes": len(raw), "md5": hashlib.md5(raw).hexdigest(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": "https://zenodo.org/records/1219899", "license": "CC-BY-NC-4.0",
        "api_metadata_checked_this_run": record is not None,
        "acquisition": "local_copy" if local_dataset else "manual_upload" if manual_dataset_upload else "zenodo_download",
    }
    assert dataset_evidence["md5"] == expected_md5
    assert dataset_evidence["sha256"] == expected_sha256
    assert len(raw) == reference["dataset"]["bytes"]
    print(json.dumps(dataset_evidence, indent=2))
    ''')
    md('''
    ## 5. Описание и лицензия
    Датасет содержит 20 491 отзыв TripAdvisor: `S.No.`, `Review`, `Rating`.
    Используется выпуск Zenodo под **CC BY-NC 4.0**: некоммерческое использование
    с указанием авторства и источника. Запись опубликована Barkha Bansal;
    происхождение связано с работой Alam, Ryu и Lee 2016 года.
    Страны, отели и даты не представлены отдельными полями. Звёзды служат косвенной
    разметкой: 1–2 → negative, 3 → neutral, 4–5 → positive.
    Лицензия Zenodo не подтверждает лицензию другой публикации на Kaggle.
    ''')
    code('''
    display(Markdown((WORK / "reports/dataset_cards/tripadvisor_hotel_reviews.md").read_text(encoding="utf-8")))
    ''')
    md('''
    ## 6. Очистка и preprocessing
    Используем исходные `read_reviews()` и `clean_review()`: UTF-8 с surrogateescape,
    замена некорректных байтов, Unicode NFKC, удаление контактных шаблонов,
    casefold и нормализация пробелов. Дубликаты объединяются по очищенному тексту;
    группы с конфликтующими метками исключаются. Просматриваем сводку, не публикуя raw-тексты.
    ''')
    code('''
    preparation = json.loads(worker("""
    import json
    from nlp.train_sentiment import read_reviews
    texts, labels, preparation = read_reviews()
    print(json.dumps(preparation))
    """))
    print(json.dumps(preparation, indent=2))
    ''')
    md('''
    ## 7. Exploratory data analysis
    Проверяем схему, оценки, пустые строки, длины текстов и повторы; не используем
    test-результаты для выбора признаков или параметров. Это описательный EDA;
    дополнительные изменения preprocessing здесь не выполняются.
    ''')
    code('''
    import csv
    import statistics
    import unicodedata
    from collections import Counter
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8", errors="surrogateescape"), newline=""), strict=True)
    assert reader.fieldnames == ["S.No.", "Review", "Rating"]
    rows = list(reader)
    assert all(set(row) == set(reader.fieldnames) and all(value is not None for value in row.values()) for row in rows)
    assert all(row["Rating"] in {"1", "2", "3", "4", "5"} for row in rows)
    lengths = [len(row["Review"].split()) for row in rows]
    normalized = [" ".join(unicodedata.normalize("NFKC", row["Review"]).casefold().split()) for row in rows]
    eda = {
        "raw_rows": len(rows), "unique_ids": len({row["S.No."] for row in rows}),
        "rating_counts": dict(Counter(row["Rating"] for row in rows)),
        "empty_raw": sum(not row["Review"].strip() for row in rows),
        "exact_duplicates": len(rows) - len({row["Review"] for row in rows}),
        "normalized_duplicates": len(rows) - len(set(normalized)),
        "word_count_min_median_max": [min(lengths), statistics.median(lengths), max(lengths)],
    }
    print(json.dumps(eda, indent=2))
    ''')
    md('''
    ## 8. Визуализация распределения классов
    Преобладание positive объясняет высокий accuracy baseline. Macro-F1 лучше
    показывает проблему редких классов. График строится в отдельном окружении.
    ''')
    code('''
    print(worker("""
    import matplotlib.pyplot as plt
    from collections import Counter
    from nlp.train_sentiment import read_reviews
    from nlp.sentiment import SENTIMENT_LABELS
    _, labels, _ = read_reviews()
    counts = Counter(labels)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(SENTIMENT_LABELS, [counts[label] for label in SENTIMENT_LABELS])
    ax.set(ylabel='Reviews', title='Cleaned sentiment distribution')
    fig.tight_layout()
    fig.savefig('results/class_distribution.png', dpi=130)
    plt.close(fig)
    """))
    display(Image(filename=str(WORK / "results/class_distribution.png")))
    ''')
    md('''
    ## 9. Дубликаты и leakage checks
    ## 10. Стратифицированное train/validation/test разбиение
    Восстанавливаем два исходных train_test_split с seed 42: 80/20 development/test,
    затем 80/20 train/validation. Итого 64% / 16% / 20% с округлением sklearn.
    Словарь TF-IDF обучается только на train внутри исходного скрипта.
    Проверка текстовых пересечений не исключает скрытые повторы отелей или смысловых текстов.
    ''')
    code('''
    split_evidence = json.loads(worker("""
    import json
    from collections import Counter
    from sklearn.model_selection import train_test_split
    from nlp.train_sentiment import read_reviews, RANDOM_SEED
    texts, labels, _ = read_reviews()
    dev_x, test_x, dev_y, test_y = train_test_split(texts, labels, test_size=0.20, stratify=labels, random_state=RANDOM_SEED)
    train_x, val_x, train_y, val_y = train_test_split(dev_x, dev_y, test_size=0.20, stratify=dev_y, random_state=RANDOM_SEED)
    assert len(texts) == len(set(texts))
    assert not (set(train_x) & set(val_x) or set(train_x) & set(test_x) or set(val_x) & set(test_x))
    print(json.dumps({'counts': {'train':len(train_y), 'validation':len(val_y), 'test':len(test_y)},
        'class_counts':{name:dict(Counter(y)) for name,y in [('train',train_y),('validation',val_y),('test',test_y)]},
        'cleaned_text_overlap':0, 'seed':RANDOM_SEED}))
    """))
    assert split_evidence["counts"] == reference["split_counts"]
    print(json.dumps(split_evidence, indent=2))
    ''')
    md('''
    ## 11. Baseline classifier
    Baseline — `DummyClassifier(strategy="most_frequent")`; он обучается на train
    и всегда выбирает самый частый класс. В следующей ячейке baseline и финальная
    модель обучаются **один раз** исходным скриптом. Обучение не переписано в ноутбуке.

    ## 12. TF-IDF и Logistic Regression
    TF-IDF: `ngram_range=(1,2)`, `min_df=3`, `sublinear_tf=True`.
    LogisticRegression: `class_weight="balanced"`, `max_iter=500`, `random_state=42`;
    остальные исходные defaults сохраняются благодаря закреплённому sklearn.

    Скрипт также выбирает порог на validation, оценивает test и атомарно экспортирует
    артефакт в **отдельную папку WORK/models**. Он не видит локальную модель разработчика.
    ''')
    code('''
    training_started = time.perf_counter()
    completed = subprocess.run(
        [str(PYTHON), "-m", "nlp.train_sentiment"], cwd=WORK, env=worker_env,
        capture_output=True, text=True, encoding="utf-8",
    )
    training_seconds = time.perf_counter() - training_started
    (WORK / "results/training.stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (WORK / "results/training.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    if completed.stderr:
        print(completed.stderr)
    training = json.loads(completed.stdout)
    assert training["split_counts"] == split_evidence["counts"]
    assert training["preparation"] == preparation
    print("Training, evaluation and export seconds:", training_seconds)
    print("Baseline:", json.dumps(training["baseline_test"], indent=2))
    ''')
    md('''
    ## 13. Выбор confidence threshold по validation
    Выбирается первый порог из 0,50–0,90 с шагом 0,05, при котором validation accuracy
    среди принятых ≥0,80 и coverage ≥0,20. Нужно минимум два совпавших TF-IDF-признака.
    Локально выбран 0,50. Colab не принуждается к этому числу: различие выводится
    и сохраняется, без выбора по test или повторного обучения ради совпадения.
    ''')
    code('''
    print("Selected threshold:", training["decision_threshold"])
    print("Validation:", json.dumps(training["threshold_validation"], indent=2))
    print("Local threshold:", reference["confidence"]["threshold"])
    ''')
    md('''
    ## 14. Итоговая оценка test
    ## 15. Classification report
    Test не использовался для обучения или выбора порога. Precision — доля верных
    среди прогнозов класса; recall — доля найденных объектов истинного класса;
    F1 объединяет precision и recall. Support — число текстов класса.
    ''')
    code('''
    def show_table(headers, records):
        head = "".join("<th>" + html.escape(str(value)) + "</th>" for value in headers)
        body = "".join("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in row) + "</tr>" for row in records)
        display(HTML("<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>"))

    show_table(["Class", "Precision", "Recall", "F1", "Support"], [
        [label, *[training["classifier_test"][label][metric] for metric in ["precision", "recall", "f1-score", "support"]]]
        for label in ["negative", "neutral", "positive", "macro avg", "weighted avg"]
    ])
    print("Accuracy:", training["classifier_test"]["accuracy"])
    ''')
    md('''
    ## 16. Confusion matrix и независимая оценка экспортированной модели
    Вновь загружаем только что созданный доверенный артефакт; повторно восстанавливаем
    исходные split и используем `prediction_scores()` и `selective_metrics()`.
    Это проверка экспорта, а не второе обучение. Строки матрицы — истинные классы,
    столбцы — прогнозируемые. В validation-таблице ниже показываем все кандидаты порога,
    но не заменяем выбранный исходным скриптом порог.
    ''')
    code('''
    evaluation_started = time.perf_counter()
    evaluation = json.loads(worker("""
    import json
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
    from sklearn.model_selection import train_test_split
    from nlp.sentiment import load_sentiment_model, SENTIMENT_LABELS
    from nlp.train_sentiment import read_reviews, prediction_scores, selective_metrics, RANDOM_SEED, CONFIDENCE_THRESHOLDS
    texts, labels, _ = read_reviews()
    dev_x, test_x, dev_y, test_y = train_test_split(texts, labels, test_size=0.20, stratify=labels, random_state=RANDOM_SEED)
    train_x, val_x, train_y, val_y = train_test_split(dev_x, dev_y, test_size=0.20, stratify=dev_y, random_state=RANDOM_SEED)
    model = load_sentiment_model()
    result = {}
    for name, x, y in [('validation',val_x,val_y), ('test',test_x,test_y)]:
        predictions, scores, has_features = prediction_scores(model.pipeline, x)
        accepted = has_features & (scores >= model.confidence_threshold)
        truth = np.asarray(y)
        selected_report = classification_report(truth[accepted], predictions[accepted], labels=SENTIMENT_LABELS, output_dict=True, zero_division=0)
        per_class = {}
        for label in SENTIMENT_LABELS:
            mask = truth == label
            selected = mask & accepted
            count = int(selected.sum())
            correct = int((predictions[selected] == label).sum())
            per_class[label] = {'support':int(mask.sum()), 'accepted_count':count, 'correct_accepted':correct,
                'coverage':float(accepted[mask].mean()), 'accuracy_on_accepted_true_class':correct/count if count else None,
                'accepted_subset_metrics':selected_report[label]}
        result[name] = {'classification_report':classification_report(y,predictions,labels=SENTIMENT_LABELS,output_dict=True,zero_division=0),
            'selective':selective_metrics(y,predictions,accepted), 'selective_by_true_class':per_class,
            'confusion_matrix':confusion_matrix(y,predictions,labels=SENTIMENT_LABELS).tolist()}
        if name == 'validation':
            result['validation_candidates'] = [{'threshold':t, **selective_metrics(y,predictions,has_features & (scores >= t))} for t in CONFIDENCE_THRESHOLDS]
        else:
            fig, ax = plt.subplots(figsize=(6,5))
            ConfusionMatrixDisplay.from_predictions(y,predictions,labels=SENTIMENT_LABELS,display_labels=SENTIMENT_LABELS,ax=ax,colorbar=False)
            fig.tight_layout()
            fig.savefig('results/confusion_matrix.png',dpi=130)
            plt.close(fig)
    tfidf = model.pipeline.named_steps['tfidf']
    params = tfidf.get_params(deep=False)
    params['dtype'] = f'{tfidf.dtype.__module__}.{tfidf.dtype.__qualname__}'
    result['hyperparameters'] = {'tfidf':params, 'classifier':model.pipeline.named_steps['classifier'].get_params(deep=False)}
    result['vocabulary_size'] = len(tfidf.vocabulary_)
    print(json.dumps(result))
    """))
    evaluation_seconds = time.perf_counter() - evaluation_started
    assert evaluation["test"]["classification_report"] == training["classifier_test"]
    assert evaluation["test"]["selective"] == training["threshold_test"]
    assert evaluation["validation"]["selective"] == training["threshold_validation"]
    display(Image(filename=str(WORK / "results/confusion_matrix.png")))
    show_table(["Threshold", "Coverage", "Selective accuracy"], [
        [item["threshold"], item["coverage"], item["accuracy_on_accepted"]] for item in evaluation["validation_candidates"]
    ])
    ''')
    md('''
    ## 17. Baseline против финальной модели и локального reference
    Не требуем точного равенства между Windows и Linux, версиями Python и BLAS.
    Выводим реальные значения и signed delta. Параметры и размеры выборок должны
    сохраняться; расхождение качества или порога нужно обсудить, а не скрывать.
    Исходный скрипт останавливается, если модель не превосходит baseline Macro-F1:
    при таком сбое сохраните stderr, не обходите эту проверку.
    ''')
    code('''
    local_metrics = {
        "baseline_macro_f1": reference["baseline"]["test"]["macro avg"]["f1-score"],
        "macro_f1": reference["evaluation"]["test"]["classification_report"]["macro avg"]["f1-score"],
        "accuracy": reference["evaluation"]["test"]["classification_report"]["accuracy"],
        "threshold": reference["confidence"]["threshold"],
        "coverage": reference["evaluation"]["test"]["selective"]["coverage"],
        "selective_accuracy": reference["evaluation"]["test"]["selective"]["accuracy_on_accepted"],
    }
    actual_metrics = {
        "baseline_macro_f1": training["baseline_test"]["macro avg"]["f1-score"],
        "macro_f1": training["classifier_test"]["macro avg"]["f1-score"],
        "accuracy": training["classifier_test"]["accuracy"], "threshold": training["decision_threshold"],
        "coverage": training["threshold_test"]["coverage"],
        "selective_accuracy": training["threshold_test"]["accuracy_on_accepted"],
    }
    comparison = {name:{"local":value, "this_run":actual_metrics[name], "delta":actual_metrics[name]-value} for name,value in local_metrics.items()}
    show_table(["Metric", "Local reference", "This runtime", "Delta"], [[name,*values.values()] for name,values in comparison.items()])
    show_table(["Model", "Macro-F1", "Accuracy"], [
        [name, report["macro avg"]["f1-score"], report["accuracy"]]
        for name,report in [("Most frequent",training["baseline_test"]),("TF-IDF + LR",training["classifier_test"])]
    ])
    assert evaluation["hyperparameters"] == reference["hyperparameters"]
    print("Hyperparameters match the verified local reference.")
    ''')
    md('''
    ## 18. Coverage и selective accuracy
    ## 19. Поклассовая selective performance
    Coverage — доля текстов, для которых модель отвечает. Selective accuracy —
    верность среди принятых ответов. Ниже группы определены **истинным** классом:
    поклассовая верность среди принятых равна recall принятого подмножества, не precision.
    Полные precision/recall/F1 этого подмножества сохраняются в JSON.
    ''')
    code('''
    show_table(["Split", "Accepted", "Coverage", "Selective accuracy"], [
        [name, item["selective"]["accepted_count"], item["selective"]["coverage"], item["selective"]["accuracy_on_accepted"]]
        for name,item in evaluation.items() if name in {"validation","test"}
    ])
    show_table(["Split", "True class", "Accepted / support", "Coverage", "Correct among accepted", "Accepted F1"], [
        [name, label, f"{item['accepted_count']} / {item['support']}", item["coverage"],
         item["accuracy_on_accepted_true_class"], item["accepted_subset_metrics"]["f1-score"]]
        for name in ["validation","test"] for label,item in evaluation[name]["selective_by_true_class"].items()
    ])
    ''')
    md('''
    ## 20. Интерактивные примеры предсказаний
    Измените review_text в форме Colab и выполните эту ячейку повторно.
    Текст передаётся как JSON через stdin, без подстановки в Python-код или shell.
    Примеры не являются новым benchmark. Кириллица отклоняется, но другие языки
    могут пройти проверку. Off-topic текст также может получить уверенную тональность.
    ''')
    code('''
    review_text = "Excellent clean hotel room with friendly helpful staff."  # @param {type:"string"}
    examples = [review_text, "", "Номер чистый", "Chambre propre et agréable", "Otel temiz ve güzel",
                "Quarto limpo e agradável", "ห้องพักสะอาด", "Excellent friendly election campaign"]
    predictions = json.loads(worker("""
    import json, sys
    from nlp.sentiment import load_sentiment_model, predict_sentiment
    model = load_sentiment_model()
    examples = json.load(sys.stdin)
    print(json.dumps([predict_sentiment(text, model=model) for text in examples]))
    """, examples))
    show_table(["Example", "Status", "Label", "Confidence"], [
        [text, result["status"], result["label"], result["confidence"]] for text,result in zip(examples,predictions)
    ])
    ''')
    md('''
    ## 21. Экспорт модели, checksum и пакет результатов
    Модель уже экспортирована исходным скриптом. Сейчас фиксируем фактический SHA-256,
    размер, параметры, окружение, метрики, источник и времена этого запуска.
    Побайтового совпадения joblib между платформами не требуем. Загружайте только
    доверенные joblib: pickle может выполнять код; checksum не заменяет доверие к источнику.
    Результаты не подменяют локальный reference. Исходные отзывы не входят в экспорт.
    ''')
    code('''
    model_path = WORK / "models/stay_rule_sentiment.joblib"
    model_bytes = model_path.read_bytes()
    artifact = {"path":"models/stay_rule_sentiment.joblib", "bytes":len(model_bytes),
                "sha256":hashlib.sha256(model_bytes).hexdigest()}
    run_report = {
        "runtime_kind":"google.colab" if colab_files else "local_notebook_verification",
        "method":"unchanged python -m nlp.train_sentiment in a separate source workspace",
        "dataset":dataset_evidence, "eda":eda, "split":split_evidence,
        "training":training, "evaluation":evaluation, "comparison_to_local":comparison,
        "environment":json.loads((WORK / "results/environment.json").read_text()),
        "source_bundle_sha256":bundle_sha256, "source_manifest":manifest, "artifact":artifact,
        "timing_seconds":{"setup":setup_seconds, "dataset_acquisition":download_seconds,
                          "training_evaluation_export":training_seconds, "artifact_reevaluation_and_plot":evaluation_seconds},
    }
    (WORK / "results/nlp_runtime_report.json").write_text(json.dumps(run_report,indent=2),encoding="utf-8")
    (WORK / "results/artifact.sha256").write_text(artifact["sha256"] + "  " + artifact["path"] + "\\n",encoding="utf-8")
    result_zip = WORK / "nlp_colab_results.zip"
    with ZipFile(result_zip, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted((WORK / "results").iterdir()):
            if path.is_file():
                archive.write(path, path.relative_to(WORK).as_posix())
        archive.write(model_path, artifact["path"])
        for name in ["nlp/sentiment.py", "nlp/train_sentiment.py", "requirements-nlp-colab.txt",
                     "reports/dataset_cards/tripadvisor_hotel_reviews.md"]:
            archive.write(WORK / name, name)
    print(json.dumps(artifact,indent=2))
    print("Results ZIP:", result_zip)
    ''')
    code('''
    download_results = False  # @param {type:"boolean"}
    if download_results:
        if colab_files is None:
            print("Local results:", result_zip)
        else:
            colab_files.download(str(result_zip))
    ''')
    md('''
    ## 22. Ограничения и выводы
    Локальный reference: Macro-F1 0,711326450 против baseline 0,282757329;
    accuracy 0,843376433, threshold 0,50, coverage 86,118566%, selective accuracy 89,660057%.
    Это **локальные** значения, а результаты текущего runtime находятся в таблицах выше.
    При расхождении сохраните JSON, stderr, версии и подписанные delta; не меняйте
    split, seed или параметры ради совпадения. Если запуск остановился, успешный Colab
    эксперимент ещё не подтверждён.

    Слабый neutral-класс локально имеет F1 0,421390; общая accuracy скрывает дисбаланс.
    Уверенность не калибрована. Эвристика кириллицы не определяет все неанглийские языки;
    детектора тематики нет. Страны, отели и даты не известны, переносимость не доказана.
    Отзывы — мнения пользователей, не проверенные факты и не рекомендации о визах.

    Сохраните выполненный ipynb через File → Download → Download .ipynb и скачайте
    `nlp_colab_results.zip` (download_results=True, повторно выполните предыдущую ячейку).
    Файлы runtime временные: [Colab FAQ](https://research.google.com/colaboratory/faq.html).
    Не публикуйте сырой CSV или модель без проверки условий лицензии и политики проекта.
    ''')
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "colab": {"provenance": []},
    }, "cells": cells}


if __name__ == "__main__":
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(NOTEBOOK_PATH)
