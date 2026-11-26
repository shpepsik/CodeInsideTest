# STS: подготовка данных и эксперимент YOLO

Проект для проверки 40 дорожных кадров и воспроизводимого локального эксперимента.
Все 40 кадров сохранены после ручной проверки в отдельном STS-AnnotationEditor.
Финальная версия содержит 812 боксов. Исходная неполная разметка сохранена отдельно.
Подготовлено разбиение 28 train / 6 val / 6 test по визуально проверенным группам сцен.
Выполнены dry-run и 3 эпохи CPU на дорожных данных. Результат mAP50 и mAP50-95 на test — 0:
короткое обучение с нуля проверяет работоспособность, но не даёт полезного детектора.
Подробности и ограничения разметки: `reports/final_review.md`, `reports/experiment_report.md`.
Синтетические эксперименты являются отдельными техническими проверками и в итоговые метрики не входят.

## Воспроизведение финальной версии без редактора

После установки зависимостей выполните из корня репозитория:

```powershell
python -m src.restore_reviewed
python -m src.prepare_dataset --input data/raw/restored-final-v1 --output data/processed/final-v1 --reports reports --split-plan configs/split_plan.json --seed 42
python -m src.run_experiment --data data/processed/final-v1/dataset.yaml --runs runs/road-final-v1 --dry-run
python -m src.run_experiment --data data/processed/final-v1/dataset.yaml --runs runs/road-final-v1 --epochs 3 --device cpu
tensorboard --logdir runs/road-final-v1
```

Восстановление проверяет SHA-256 исходных изображений и сохранённых исправленных labels.
Не создавайте эти каталоги повторно поверх готового экспорта: используйте новую версию
пути либо отдельный чистый checkout. Исходные фото не дублируются в Git, исправленные
текстовые labels и манифест находятся в `annotations/final-v1`.
План разбиения зафиксирован до обучения; test не использовался для подбора параметров.

## Установка из чистого окружения

Python 3.11, Git. Команды PowerShell из корня репозитория:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

При запрете активации запускайте `.\.venv\Scripts\python.exe` вместо `python`.
Установка зависимостей требует интернета; стандартная конфигурация модели создаётся
из архитектуры `yolo11n.yaml` и не требует скачивания предварительно обученных весов.

## Проверка исходной выборки

```powershell
python -m src.validate_labels --input test_data/traffic_v5_mini --report reports/original_validation.json
```

Ненулевой код возврата ожидаем: есть отсутствующие аннотации и ошибки.
Проверяются читаемость изображений, ID классов, конечность чисел, положительные размеры,
границы боксов, наличие разметки и лишние файлы. Визуальную полноту эта проверка не определяет.
Порядок 11 классов берётся из `classes.txt`, ID начинаются с 0.

## После ручной проверки всех 40 кадров

Сохраняйте правки кнопкой «Сохранить и дальше». Редактор размещён рядом с репозиторием.

```powershell
python -m src.export_editor --editor ../STS-AnnotationEditor --output data/raw/reviewed-v1
python -m src.prepare_dataset --input data/raw/reviewed-v1 --output data/processed/v1 --reports reports --seed 42
```

Экспорт читает согласованный снимок SQLite и отказывается продолжать при непроверенных
кадрах. `--allow-partial` разрешает только промежуточный экспорт; он не является итоговой выборкой.
Сохраняются оригинальные изображения и отдельные YOLO txt; разметка без объектов — пустой txt.
Некорректная разметка не исправляется молча: подготовка останавливается с отчётом.

Разбиение детерминированное, с целевыми долями 70/15/15. Кадры с одной датой/серией
в имени сохраняются в одном разделе. Это эвристика: проверьте группы и отсутствие
близких кадров между разделами. При 40 кадрах баланс классов не гарантируется;
отсутствующие классы перечислены в отчёте. Совпадающие изображения между разделами запрещены.
Тестовую часть не используйте для подбора параметров.

Результаты: `dataset.yaml`, `split.json`, `reports/validation.json`,
`reports/split_statistics.json`, `reports/dataset_report.md`, `reports/samples/`,
`reports/manifest.sha256` (пути относительно обработанного датасета).
Для восстановления нужны экспортированные данные; один список хешей их не заменяет.

## Эксперимент

```powershell
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/v1/dataset.yaml --dry-run
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/v1/dataset.yaml --epochs 3 --device cpu
tensorboard --logdir runs
```

Откройте адрес, напечатанный TensorBoard. Конфигурация находится в `configs/yolo.yaml`.
По умолчанию обучение с нуля, CPU, 320 px, 3 эпохи: это короткая техническая проверка,
а не обещание высокого качества. Для осмысленного fine-tuning можно указать локальный
предобученный checkpoint в `model` и изменить параметры. Веса не коммитить.
После обучения лучший checkpoint проверяется на test, сохраняются предсказания.

Каждый запуск получает отдельную папку `runs/<UTC-время>-<ID>/`:

- `metadata.json`: параметры, версии Python/библиотек, Git commit и признак незакоммиченных правок;
- `data-manifest.json`: SHA-256 данных, общий хеш версии данных в metadata;
- `tensorboard/`: собственный `SummaryWriter` пишет метаданные, размеры разделов,
  train loss, val loss, precision, recall, mAP50, mAP50-95, learning rate и test metrics;
- `train/weights/best.pt`, `last.pt`, графики и confusion matrix;
- `test/`, `test-metrics.json`, `predictions/`: результаты итоговой проверки и картинки;
- `status.json`: успех или ошибка. В dry-run метрики обучения не выдумываются.

В TensorBoard также записываются изображения из train/test/predictions.
Все логи локальные. Абсолютные пути создаются только в runtime YAML внутри игнорируемого runs.

## Независимая техническая проверка

```powershell
python -m src.smoke_test
```

Создаёт 12 синтетических изображений, проверяет подготовку, dry-run и одну эпоху CPU.
Входные данные и результаты находятся в `runs/synthetic-check-*`.
Эти метрики нельзя предъявлять как качество модели на дорожной выборке.

## Git и передача результата

Исходная мини-выборка включена в Git. Веса, логи, .venv, обработанные данные и секреты
исключены через .gitignore. Промежуточные версии данных не перезаписываются.
Git-репозиторий с историей коммитов: https://github.com/shpepsik/CodeInsideTest.
Веса и логи предоставляются отдельно от Git в архиве runs.zip.

Текущая финальная версия уже экспортирована, разделена и проверена коротким обучением.
Для следующих правок создавайте новую версию labels и данных; фиксируйте изменения в Git.
Для сдачи передайте Git-репозиторий, отдельно обработанную выборку с SHA-256 и папку runs.
Полное длительное обучение по ТЗ не требуется.

Документация: [Ultralytics callbacks](https://docs.ultralytics.com/usage/callbacks/),
[PyTorch SummaryWriter](https://docs.pytorch.org/docs/stable/tensorboard.html).
