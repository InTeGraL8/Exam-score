# Exam Score — предсказание итогового балла за экзамен

Проект на Python для предсказания итогового балла за экзамен (`exam_score`) с помощью градиентного бустинга **CatBoostRegressor**. Модель учитывает демографические данные, привычки студента и условия подготовки.

## Описание

Датасет содержит **20 000** записей о студентах с 12 признаками и целевой переменной `exam_score`. Модель обучается на 80% данных, оценивается на оставшихся 20%.

## Стек

- Python 3.9+
- `pandas` — загрузка и обработка данных
- `catboost` — модель `CatBoostRegressor`
- `scikit-learn` — разбиение выборки и метрики

## Структура проекта

```
Exam_Score/
├── main.py                      # Загрузка, обучение, оценка
├── Exam_Score_Prediction.csv    # Исходный датасет
├── requirements.txt
├── README.md
└── .gitignore
```

## Признаки датасета

| Признак | Описание |
|---------|----------|
| `student_id` | ID студента |
| `age` | Возраст |
| `gender` | Пол |
| `course` | Курс обучения |
| `study_hours` | Часы самостоятельной подготовки |
| `class_attendance` | Посещаемость занятий (%) |
| `internet_access` | Доступ к интернету |
| `sleep_hours` | Часы сна |
| `sleep_quality` | Качество сна |
| `study_method` | Способ подготовки |
| `facility_rating` | Оценка инфраструктуры |
| `exam_difficulty` | Сложность экзамена |
| `exam_score` | Целевая переменная — итоговый балл |

## Параметры модели

| Параметр | Значение |
|----------|----------|
| Алгоритм | CatBoostRegressor |
| Категориальные признаки | `gender`, `course`, `internet_access`, `sleep_quality`, `study_method`, `facility_rating`, `exam_difficulty` |
| Learning rate | 0.1 |
| Depth | 4 |
| Iterations | 500 |
| Test size | 20% |

## Результаты (тестовая выборка)

| Метрика | Значение |
|---------|----------|
| MAE | 7.91 |
| MSE | 96.59 |
| RMSE | 9.83 |
| R² | 0.730 |

## Установка и запуск

```bash
git clone https://github.com/InTeGraL8/Exam_Score.git
cd Exam_Score

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
python main.py
```

## Идеи для доработки

- Сохранение обученной модели (`.cbm`)
- Подбор гиперпараметров через `GridSearchCV`
- CLI или веб-интерфейс для предсказания по одному студенту
