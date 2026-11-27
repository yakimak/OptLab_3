# Лабораторная работа №3
## MILP-модель дискретного выбора: размещение складов

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-HiGHS-8CAAE6?logo=scipy&logoColor=white)
![MILP](https://img.shields.io/badge/optimization-MILP-8E44AD)
![Status](https://img.shields.io/badge/status-completed-27AE60)

**Студент:** Якимов Максим Андреевич  
**Группа:** Б24-517, № 31  
**Вариант:** 1  
**Дисциплина:** «Методы оптимизации. Линейное программирование»
**Репозиторий:** <https://github.com/yakimak/OptLab_3>

---

## Дашборд

![Дашборд ЛР №3](results/lab3_dashboard.png)

## Постановка задачи

Facility location: 6 кандидатов, 8 клиентов. Выбрать открываемые склады и
распределить клиентов, минимизируя фиксированные затраты открытия и
транспортные затраты.

$$\min \sum_i f_i y_i + \sum_i\sum_j c_{ij}x_{ij}$$

при ограничениях

$$\sum_i x_{ij}=d_j,\qquad \sum_j x_{ij}\le q_i y_i,\qquad
y_i\in\{0,1\},\ x_{ij}\ge0.$$

Данные — `data/candidates.csv`, `data/clients.csv`, `data/transport.csv`,
seed `10131`.

## Результат

**Открыты C1, C2, C3, C4. Затраты — 4959.85 тыс. руб.** Проверка: нарушения
спроса, мощности и бинарности равны 0.

### LP-релаксация и big-M

| Формулировка | LP | MILP | Gap |
|---|---:|---:|---:|
| Слабая | 4796.75 | 4959.85 | 3.29 % |
| **Сильная** | 4854.12 | 4959.85 | **2.13 %** |

Сильная формулировка добавляет $x_{ij}\le d_j y_i$ и сокращает зазор.

## Сценарии

| Сценарий | Затраты | Открыты |
|---|---:|---|
| Базовый | 4959.85 | C1, C2, C3, C4 |
| Спрос +20 % | 6026.50 | C1, C2, C3, C4, C6 |
| Стресс: спрос +30 %, C1 недоступен | infeasible, дефицит 53 | — |
| Восстановление: C1 недоступен | 5803.85 | C2, C3, C4, C5, C6 |

Жадная эвристика: 5117.60 (зазор 3.18 %). Масштабирование: 4×10, 6×20,
8×40 — время MILP 0.020, 0.032, 0.210 с, зазор 0.24–3.10 %.

## Задания со звёздочкой

Для оценки «отлично» выполнены три задания со звёздочкой — отдельные скрипты
в [`star_tasks/`](star_tasks/), подробные пояснения в
[`star_tasks/README.md`](star_tasks/README.md).

| № | Задание | Ключевой результат |
|---|---|---|
| 1 | Сравнение MILP-формулировок (п. 6) | Завышенный big-M $10q_i$ даёт gap 59.2 % против 1.7 % у сильной; все формулировки дают один оптимум |
| 2 | Двухэтапная стохастическая модель (п. 7) | Стохастика 6017.29 против EV 7651.74; **VSS = 1634.45**, **EVPI = 858.63** тыс. руб. |
| 3 | Эластичный фильтр (п. 3) | Минимальный дефицит стресса — 53 ед.; восстановление стоит +740.74 тыс. руб. |

Подробные отчёты: [`star1_formulations.md`](star_tasks/star1_formulations.md),
[`star2_stochastic.md`](star_tasks/star2_stochastic.md),
[`star3_elastic.md`](star_tasks/star3_elastic.md).

## Графики

| Карта складов | Формулировки |
|---|---|
| ![Карта](results/lab3_map.png) | ![Формулировки](results/lab3_formulations.png) |

| Масштабирование | Сценарии |
|---|---|
| ![Масштабирование](results/lab3_scaling.png) | ![Сценарии](results/lab3_scenarios.png) |

## Запуск

```bash
pip install -r requirements.txt
python generate_data.py
python main.py
```

Пересчитать базовую ЛР и все задания со звёздочкой одной командой:

```bash
python star_tasks/run_all.py
```

Отдельные задания:

```bash
python star_tasks/star1_formulations.py
python star_tasks/star2_stochastic.py
python star_tasks/star3_elastic.py
```

Выход: `results/lab3_solution.csv`, `lab3_formulations.csv`,
`lab3_scenarios.csv`, `lab3_greedy.csv`, `lab3_scaling.csv`, `solver.log`,
а также `results/star1_*`, `results/star2_*`, `results/star3_*`.

## Состав сдаваемых материалов

| Требование ТЗ | Файл |
|---|---|
| Исходный код | `main.py`, `generate_data.py`, `star_tasks/` |
| README с установкой и запуском | `README.md`, `star_tasks/README.md` |
| Отчёт PDF / Markdown | `report.pdf`, `report.md` |
| Данные варианта и описание генерации | `data/candidates.csv`, `data/clients.csv`, `data/transport.csv`, `data/README.md` |
| Лог солвера | `results/solver.log`, `results/star*_solver.log` |
| Таблица найденного решения | `results/lab3_solution.csv` |
| Независимая проверка | `results/verification.csv`, `results/star*_verification.csv` |
| Сценарные эксперименты | `results/lab3_scenarios.csv`, `results/star2_scenarios.csv` |
| Задания со звёздочкой | `star_tasks/star1_formulations.py`, `star2_stochastic.py`, `star3_elastic.py` + отчёты `.md` |
| Графики и схемы | `results/lab3_*.png`, `results/star1_formulations.png`, `star2_stochastic.png`, `star3_elastic.png` |

## Отчёт

Готовый PDF: [`report.pdf`](report.pdf). Исходник: [`report.md`](report.md).
