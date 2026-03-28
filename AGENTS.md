# AGENTS.md

## Назначение приложения

Репозиторий содержит локальное `Plotly Dash` приложение для реализации теоретической части диплома:

1. загрузка локального snapshot данных `ClinicalTrials.gov` по компаниям (спонсорам),
2. построение матриц сходства компаний по нескольким метрикам,
3. построение начального разбиения `π^(0)` алгоритмом `DRAC`,
4. запуск динамики односторонних улучшений (`BRD`) для правил дележа `AD` и `ES`,
5. пошаговая визуализация кластеризации, выплат, кандидатов ходов и численных формул из диплома.

## Важные правила

- UI приложения **не делает сетевых запросов**.
- Приложение работает только с **локальным snapshot** (`JSON`) из репозитория или пути в `CLINICAL_TRIALS_DATASET_PATH`.
- Сценарии расчёта сохраняются локально в `JSON` (по умолчанию `data/thesis_scenarios.json`).
- Для обновления данных используется отдельный exporter/парсеры (см. ниже).
- Все алгоритмы (`DRAC`, `AD`, `ES`, `BRD`) реализованы детерминированно.

## Основные пути

- Snapshot по умолчанию: `data/clinical_trials_by_sponsor.json`
- Переменная окружения для snapshot: `CLINICAL_TRIALS_DATASET_PATH`
- Сценарии по умолчанию: `data/thesis_scenarios.json`
- Переменная окружения для сценариев: `THESIS_SCENARIOS_PATH`
- Entry-point приложения: `app/app.py`
- Новый UI и callbacks: `app/thesis/dashboard.py`
- Алгоритмы/логика: `app/thesis/*.py`
- Хранилище сценариев: `app/thesis/scenario_store.py`
- Структурная аналитика: `app/thesis/structure_analysis.py`
- Парсер ClinicalTrials.gov: `data/parsers/clinical_trials.py`
- API client ClinicalTrials.gov v2: `data/parsers/clinical_trials_api.py`
- Exporter snapshot: `data_fetch/build_clinical_trials_dataset.py`

## Команды

### Запуск приложения

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.app
```

### Обновление snapshot (парсеры / exporter)

```bash
python data_fetch/build_clinical_trials_dataset.py --out data/clinical_trials_by_sponsor.json
```

Можно ограничить список компаний или задать собственный запрос через аргументы exporter.
По умолчанию используется расширенный `DEFAULT_SPONSORS` (больше компаний для выгрузки).

### Тесты

```bash
pytest
```

## Формат snapshot (schema v2)

Exporter пишет `schema_version: 2` и расширенные данные в `sponsors[*]`.

Ожидаемые важные поля в `sponsors[*]`:

- `name`, `expr`, `total_trials`
- `phase_counts`
- `status_counts`
- `study_type_counts`
- `condition_counts`
- `condition_mesh_counts`, `condition_ancestor_counts` (если доступны из `derivedSection`)
- `condition_browse_branch_counts`, `condition_browse_leaf_counts`
- `intervention_counts` (если доступны)
- `intervention_other_name_counts`
- `intervention_browse_branch_counts`, `intervention_browse_leaf_counts`
- `keyword_counts` (если доступны)
- `country_counts` (если доступны)
- `location_status_counts`
- `arm_group_type_counts`
- `design_who_masked_counts`
- `enrollment_type_counts`
- `patient_registry_counts`
- `minimum_age_counts`, `maximum_age_counts`
- `primary_outcome_measure_counts`, `secondary_outcome_measure_counts`, `other_outcome_measure_counts`
- `endpoint_category_counts`
- `research_area_counts` (доменная сегментация)
- `status_timeline`
- `successes`, `active_trials`, `completed_trials`
- `mean_enrollment`, `median_enrollment` (если хватает данных)
- `studies` (компактные per-study записи для preview и feature engineering)

`companies[*]` сохраняется как legacy-shortcut для обратной совместимости, но приложение предпочитает `sponsors[*]`.

## Доменная сегментация (области исследований)

Используется модуль `app/thesis/domain_mapping.py`.

Порядок fallback:

1. если в записи исследования уже есть `research_areas` / `areas`, использовать их,
2. иначе применить rule-based mapping по (включая нормализованные термины, если они есть):
   - `condition_mesh_terms`
   - `condition_ancestor_terms`
   - `conditions`
   - `intervention_mesh_terms`
   - `intervention_ancestor_terms`
   - `interventions`
   - `intervention_other_names`
   - `keywords`
   - `title` / `brief_title` / `official_title`

Это нужно для:

- графиков распределения по областям исследований,
- similarity-метрик по доменному спектру компаний.

## Дополнительные доменные/методические распределения (обязательные в UI)

Приложение должно по возможности показывать распределения по данным ClinicalTrials.gov v2:

- `StdAge` (доли/число исследований на `Child`, `Adult`, `Older Adult`)
- `InterventionType`
- `ObservationalModel`
- `PrimaryPurpose`

При наличии в snapshot также поддерживать и показывать (в агрегатах/таблицах):

- `InterventionModel`
- `Allocation`
- `Masking`
- `TimePerspective`
- `SamplingMethod`
- `Sex`
- `HealthyVolunteers`

Для улучшения качества кластеризации предпочтительно использовать нормализованные термины из `derivedSection`
(`ConditionMeshTerm`, `ConditionAncestorTerm`, `InterventionMeshTerm`, `InterventionAncestorTerm`) при наличии,
а сырые `Condition`/`Keyword` оставлять как fallback.

## Детерминизм алгоритмов

### DRAC

- центр выбирается по максимальному `η_i`,
- при равенстве используется фиксированный порядок индексов игроков (после сортировки компаний),
- обход множеств и очереди расширения выполняется в фиксированном порядке.

### BRD (AD / ES)

На каждом шаге выбирается выгодный ход с максимальным `Δ`.

Tie-break при равенстве:

1. максимальный `Δ`,
2. меньший индекс игрока,
3. переход в существующий кластер раньше singleton,
4. лексикографический порядок целевого кластера.

Cycle detection:

- используется canonical signature разбиения,
- при повторе разбиения динамика останавливается с причиной `cycle_detected`.

## Что обязательно поддерживать в UI

- выбор метрики сходства (включая агрегатный режим),
  - в т.ч. профили по методологии и популяции, если они доступны в snapshot,
- heatmap матрицы `S` и центрированной матрицы `A = S - μ`,
- `DRAC` разбиение `π^(0)` и trace DRAC-процесса,
- запуск `AD` / `ES`,
- пошаговая визуализация динамики,
- таблица выплат всех игроков на шаге,
- таблица всех кандидатов ходов `M(π)` и `top-K`,
- блок с численной подстановкой формулы для выбранного best-response,
- сравнение финальных результатов `AD` vs `ES`.
- управление сценариями:
  - явное сохранение сценария,
  - удаление сценария с подтверждением,
  - реестр сохранённых сценариев.
- структурный анализ по `d_pair`:
  - сравнение любых двух совместимых структур (`π^(0)`, `π*_AD`, `π*_ES`),
  - матрица попарных сравнений `d_pair`,
  - список компаний с максимальной перестройкой принадлежности,
  - таблицы расхождений пар (`together -> apart`, `apart -> together`).
- карточки структуры:
  - `V(π)`, число коалиций, распределение размеров,
  - средний/медианный/максимальный размер,
  - шаги стабилизации,
  - AD: `ū^(A)` и `Var_A`, ES: нулевая внутрикластерная дисперсия.
- коалиционный `drill-down`:
  - состав, `v(C)`, вклады участников,
  - внутренние/внешние связи по `A`,
  - пограничные ходы (incoming/outgoing) с ранжированием по `|Δ|`.

## Формат сценариев (scenario schema)

`data/thesis_scenarios.json`:

- `schema_version`
- `updated_at`
- `scenarios[]`, где сценарий содержит:
  - `id`, `name`, `created_at`, `updated_at`
  - `snapshot_meta` (`path`, `generated_at`, `schema_version`, `fields`, `signature`)
  - `companies` (агрегаты + `studies_count`, без `studies`)
  - `config` (`metric`, `weights`, `min_overlap`, `neutral_similarity`, `delta`, `gamma`, `max_steps`, `selected_rule`)
  - `artifacts` (`selected_similarity`, `selected_centered_A`, `company_names`)
  - `structures` (`pi0`, `pi_star_ad`, `pi_star_es`)
  - `traces` (`AD`, `ES`)
  - `compare_summary`

Ограничение совместимости `d_pair`: структуры из разных сценариев сравниваются только при полном совпадении множества компаний; иначе статус `incompatible`.

## При изменении парсеров/схемы данных

Если меняются поля snapshot или логика агрегации:

1. обновить exporter (`data_fetch/build_clinical_trials_dataset.py`),
2. обновить loader (`app/thesis/data_loader.py`),
3. обновить тесты parser/data-layer,
4. при необходимости обновить `schema_version` и задокументировать изменение в этом файле.
