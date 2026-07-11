"""
Предсказание итогового балла за экзамен с помощью CatBoostRegressor.
"""

import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score


class Processor:
    """Пайплайн: загрузка данных → обучение → оценка метрик."""

    CAT_FEATURES = [
        'gender', 'course', 'internet_access', 'sleep_quality',
        'study_method', 'facility_rating', 'exam_difficulty',
    ]

    def get_data(self):
        """Загружает датасет из CSV."""
        self.df = pd.read_csv('Exam_Score_Prediction.csv')

    def inf(self):
        """Выводит общую информацию о датасете."""
        print(self.df.info())
        print()

    def split(self):
        """Разделяет данные на обучающую (80%) и тестовую (20%) выборки."""
        X = self.df.drop('exam_score', axis=1)
        y = self.df['exam_score']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    def train(self):
        """Обучает CatBoostRegressor с категориальными признаками."""
        self.model = CatBoostRegressor(
            learning_rate=0.1,
            iterations=500,
            depth=4,
            random_state=42,
            cat_features=self.CAT_FEATURES,
            verbose=False,
        )
        self.model.fit(self.X_train, self.y_train)

    def predict_and_metrics(self):
        """Предсказывает на тесте и выводит регрессионные метрики."""
        predict = self.model.predict(self.X_test)
        print('\nmean_absolute_error')
        print(mean_absolute_error(self.y_test, predict))
        print('\nmean_squared_error')
        print(mean_squared_error(self.y_test, predict))
        print('\nroot_mean_squared_error')
        print(root_mean_squared_error(self.y_test, predict))
        print('\nr2_score')
        print(r2_score(self.y_test, predict))

    def main(self):
        self.get_data()
        self.inf()
        self.split()
        self.train()
        self.predict_and_metrics()


if __name__ == '__main__':
    Processor().main()
