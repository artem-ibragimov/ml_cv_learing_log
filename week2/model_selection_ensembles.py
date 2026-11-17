import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import tqdm

sns.set_theme(font_scale=1.5)

# Подготовка данных
from sklearn.preprocessing import StandardScaler

# Оценка моделей
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_predict

# Метрики
from sklearn.metrics import mean_squared_error
from sklearn.metrics import roc_auc_score, roc_curve

# Модели
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Бустеры
import catboost  # документация: https://catboost.ai/docs
import xgboost

# Подавление предупреждений
import warnings

warnings.filterwarnings("ignore")
# %matplotlib inline

# Генерируем искусственные данные из линейной зависимости с шумом
X = np.linspace(-10, 10, 20)
offset = 3
a, b = 2, 3
noise = np.random.randn(20) * offset
baseline = a * X + b
y = baseline + noise

# Разделим данные на обучающие и тестовые данные для контроля переобучения
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)
plt.figure(figsize=(10, 6))
plt.plot(X, baseline, color='red', lw=3, alpha=0.2)
plt.scatter(X_train, y_train, label="Train")
plt.scatter(X_test, y_test, label='Test')
legend_box = plt.legend(framealpha=1).get_frame()
legend_box.set_facecolor("white")
legend_box.set_edgecolor("black")
plt.show()
