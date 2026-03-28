# Диплом: кооперативно-игровая кластеризация клинических исследований

Репозиторий содержит локальное [Plotly Dash](https://dash.plotly.com/) приложение для реализации
теоретической части диплома:

- загрузка snapshot `ClinicalTrials.gov` по компаниям (спонсорам),
- построение матриц сходства (несколько метрик + агрегатный режим),
- DRAC-кластеризация для начального разбиения `π^(0)`,
- BRD-динамика для правил дележа `AD` и `ES`,
- пошаговая визуализация выплат, кандидатов ходов и формульных расчётов,
- сохранение/сравнение сценариев расчёта (`JSON` на диске),
- структурное сравнение разбиений по `d_pair` с аналитикой расхождений,
- коалиционный `drill-down` для выбранной структуры и кластера,
- расширенные распределения по областям исследований, возрастным группам (`StdAge`) и design/intervention полям (`InterventionType`, `ObservationalModel`, `PrimaryPurpose`, ...).

## Структура проекта

```
app/
├── __init__.py          # фабрика Dash-приложения
├── app.py               # entry-point для запуска локального сервера
├── assets/              # глобальные стили Dash
├── thesis/              # новый дипломный модуль (data/features/similarity/DRAC/BRD/UI)
└── ...

data/
├── clinical_trials_by_sponsor.json  # локальный snapshot для приложения
└── parsers/                         # парсеры ClinicalTrials.gov

tests/
└── test_logic.py        # unit-тесты ключевых расчётов
```

Дополнительно в корне сохранена исходная HTML-версия интерфейса (`cooperative_rnd_model_interactive.html`) для сравнения.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.app
```

После запуска сервер доступен на `http://127.0.0.1:8050/`.

## Обновление snapshot данных

```bash
python data_fetch/build_clinical_trials_dataset.py --out data/clinical_trials_by_sponsor.json
```

Snapshot используется приложением в офлайн-режиме (без сетевых запросов из UI).

## Оффлайн-эксперименты для диплома

Сравнение AD/ES при фиксированном \(\pi^{(0)}\):

```bash
python data_fetch/run_fixed_ad_es_experiment.py \
  --out-dir docs/experiments/fixed_pi0_ad_es
```

Расширенный sweep по \(\delta,\gamma\) с метриками \(d_{pair}\) и \(V(\pi)\):

```bash
python data_fetch/run_delta_gamma_sweep_extended.py \
  --out-dir docs/experiments/delta_gamma_sweep_extended
```

Чувствительность к весам логических блоков признаков (AD/ES):

```bash
python data_fetch/run_weight_block_sensitivity.py \
  --out-dir docs/experiments/weight_block_sensitivity
```

Выходные артефакты включают:

- `weight_sensitivity_metrics.csv/.json` (сводные KPI по сценариям),
- `weight_sensitivity_trajectory.csv` (пошаговые траектории AD/ES),
- `block_*__multiplier_vs_*.png` (кривые чувствительности по каждому блоку),
- `pairwise_dpair_heatmap_AD.png`, `pairwise_dpair_heatmap_ES.png`,
- `weight_sensitivity_summary_table.tex`,
- `weight_sensitivity_baseline_distance_table.tex`,
- `weight_sensitivity_key_findings.tex`.

Эксперимент leave-one-block-out (исключение блоков признаков):

```bash
python data_fetch/run_block_exclusion_experiment.py \
  --out-dir docs/experiments/block_exclusion
```

Выходные артефакты:

- `block_exclusion_metrics.csv/.json`,
- `block_exclusion_summary_table.tex`,
- `block_exclusion_size_profiles_table.tex`,
- `block_exclusion_key_findings.tex`.

## Хранение сценариев

По умолчанию сценарии сохраняются в:

`data/thesis_scenarios.json`

Путь можно переопределить переменной окружения:

```bash
export THESIS_SCENARIOS_PATH=/absolute/path/to/thesis_scenarios.json
```

Формат файла сценариев:

- `schema_version`
- `updated_at`
- `scenarios[]` (параметры расчёта, структуры `π^(0)/π*_AD/π*_ES`, trace AD/ES, матрицы и агрегаты компаний).

## Тесты

```bash
pytest
```
