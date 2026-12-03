from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 이 파일과 같은 폴더에 있는 CSV 파일을 세미콜론 구분자로 읽습니다.
folder = Path(__file__).parent
data = pd.read_csv(folder / "student-por.csv", sep=";")

# G1과 G2를 입력 데이터로, G3를 예측할 최종 성적으로 지정합니다.
features = data[["G1", "G2"]]
target = data["G3"]

# 데이터를 학습용 80%, 테스트용 20%로 나눕니다.
# random_state를 고정하면 실행할 때마다 같은 방식으로 나뉩니다.
X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42,
)

# 두 회귀 모델을 같은 학습 데이터로 학습합니다.
models = {
    "선형 회귀": LinearRegression(),
    "랜덤 포레스트 회귀": RandomForestRegressor(random_state=42),
}

scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # R²는 높을수록, MAE는 낮을수록 예측 성능이 좋습니다.
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    scores[name] = r2

    print(f"{name} - R²: {r2:.4f}, MAE: {mae:.4f}")

# 테스트 데이터의 R²가 더 높은 모델을 파일로 저장합니다.
best_model_name = max(scores, key=scores.get)
best_model = models[best_model_name]
model_path = folder / "model.joblib"
joblib.dump(best_model, model_path)

print(f"선택된 모델: {best_model_name}")
print(f"모델 저장 위치: {model_path}")
