# NeuroSeg Core

**NeuroSeg Core** — изолированное ML-ядро для автоматической 3D-сегментации опухолей головного мозга (глиом) по данным МРТ. Сервис спроектирован для работы с сокращенным клиническим протоколом сканирования на 2 модальности вместо стандартных 4 и встраивается в медицинский контур как самостоятельный микросервис.

## О проекте

- **Бизнес-цель:** ускорить рутинную разметку очагов поражения врачами-радиологами за счет автоматического формирования 3D-масок опухоли для медицинского просмотрщика.
- **Ядро (CV):** 3D-сегментация глиом (BraTS) на базе архитектуры `SegResNet`, адаптированная под 2 входных канала на основе открытого датасета **BraTS**.

## Результаты EDA (ДЗ №2)

[Ноутбук BraTS 2021](notebooks/01_eda_brats.ipynb) содержит сохранённые таблицы, графики и выводы по 1 251 кейсу; исходные МРТ для просмотра не нужны. [Дизайн-документ](docs/ml_system_design_doc.md) фиксирует решения по данным, валидации и модели, а [folds.csv](docs/eda_tables/folds.csv) — разбиение по пациентам.

Для пересчёта укажите `BRATS_ROOT` (локальные архивы или распакованные NIfTI) и выполните ячейки ноутбука по порядку. Новый отчёт пишется в `.eda/` и не заменяет опубликованные артефакты. Для обучения и оценки используйте опубликованный `folds.csv`, а не сплит локального пересчёта.

## Разработка и запуск

В проекте настроены линтеры и форматеры (Ruff). Для установки pre-commit хуков выполните:

```bash
pip install pre-commit ruff
pre-commit install
```

## HTTP-инференс (ДЗ №4)

Сервис принимает два корегистрированных, очищенных от черепа 3D NIfTI-1 (`.nii` или
`.nii.gz`), `FLAIR` и постконтрастный `T1ce`, со spacing `1×1×1` мм.
Выход — `mask.nii.gz` типа `uint8` в исходной сетке FLAIR. Метки BraTS
`0` — фон, `2` — только WT, `1` — TC без ET, `4` — ET.

Запуск из корня репозитория в PowerShell (Python 3.11 или 3.12).

```powershell
python -m pip install -r requirements-inference.txt
$env:NEUROSEG_BACKEND = 'segresnet'
$env:NEUROSEG_ARTIFACT = 'runs/hw3_smoke/segresnet_epoch_001.pt'
$env:NEUROSEG_DEVICE = 'cpu'
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

В примере используется локальный checkpoint ДЗ №3 после одной smoke-эпохи. Целевой
обученный checkpoint находится у коллеги и пока недоступен для этой проверки. Веса и
тома BraTS исключены из Git. Для повторения прогона получите тот же доверенный артефакт
и укажите его путь в `NEUROSEG_ARTIFACT`, например
`$env:NEUROSEG_ARTIFACT = 'C:\weights\segresnet_epoch_001.pt'`.
Текущий загрузчик ожидает словарь с `model` (state dict) и `config`, включая
`config.smoke_patch_size`. Совместимость целевого checkpoint с этим форматом нужно
проверить после его получения. При отсутствии или несовместимости весов `/ready`
и `/predict` отвечают HTTP 503.

Запуск без весов доступен через явный выбор
`NEUROSEG_BACKEND=threshold`, `NEUROSEG_ARTIFACT=reports/hw3_smoke/baseline_metrics.json`
и `NEUROSEG_DEVICE=cpu`. Этот режим использует опубликованные откалиброванные пороги.
Для SegResNet на GPU установите сборку PyTorch с CUDA и передайте `NEUROSEG_DEVICE=cuda:0`.
После замены артефакта или конфигурации перезапустите процесс.

Пример для локального кейса BraTS из ДЗ №3. При других путях укажите свою пару томов.

```powershell
$case = '.run_data/hw3_smoke/cases/BraTS2021_00412/BraTS2021_00412'
curl.exe -fsS http://127.0.0.1:8000/health
curl.exe -fsS http://127.0.0.1:8000/ready
curl.exe -fsS -D - -F "flair=@${case}_flair.nii.gz" -F "t1ce=@${case}_t1ce.nii.gz" http://127.0.0.1:8000/predict -o mask.nii.gz
```

Пример ответа `/ready` при запуске на CPU —
`{"status":"ready","backend":"segresnet","device":"cpu"}`.
В замере SegResNet на CUDA запрос выше вернул HTTP 200 и `Content-Type: application/gzip`.
Маска заняла 600 534 байта, после чтения имела форму `240×240×155`, ориентацию LPS и
16 007 вокселей ET. Сохраните ответ как `.nii.gz` и откройте его вместе с FLAIR
для визуальной проверки геометрии. Числа описывают технический прогон smoke-чекпоинта.

API требует `multipart/form-data` с полями `flair` и `t1ce` и заголовком
`Content-Length`. Лимиты — 32 MiB на HTTP-тело, 64 MiB на декодированный файл
и 16 777 216 вокселей на модальность. Ответ об ошибке содержит `detail.code`.
`/health` проверяет процесс, `/ready` возвращает 503 при ошибке загрузки модели.
При перегрузке `/predict` возвращает 429, при нехватке памяти — 503.

### Тесты и замеры

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Для воспроизведения замера запустите один процесс Uvicorn командой выше, подставьте его
PID из строки `Started server process`, путь к загруженному артефакту и каталоги реальных
кейсов. В Windows PID из этой строки может отличаться от PID запускающего процесса Python.
Для каждого уровня конкурентности клиенты отправляют фиксированное число запросов.

```powershell
$root = '.run_data/hw3_smoke/cases'
$serverPid = [int](Read-Host 'Uvicorn PID')
$artifact = 'runs/hw3_smoke/segresnet_epoch_001.pt'
python -m src.benchmark --server-pid $serverPid --artifact $artifact --url http://127.0.0.1:8000 --cases "$root/BraTS2021_00412" "$root/BraTS2021_01173" "$root/BraTS2021_00014" --concurrency 1 2 4 8 --requests 24 --output .run_data/segresnet_load.json
```

Скрипт делает по одному прогревочному запросу на кейс и сверяет форму, affine, тип и
допустимые метки. JSON содержит длительность каждой фазы, распределение статусов и
сводные задержки успешных запросов. Поле `successful_rps` показывает число успешных
ответов в секунду за фазу. Отчёт также содержит RSS процесса сервера, пиковые
CUDA-аллокации PyTorch и SHA-256 артефакта. Настройки сервера и измерения приведены
в [секции «Внедрение»](docs/ml_system_design_doc.md#5-внедрение).
