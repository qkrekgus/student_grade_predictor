from pathlib import Path

import joblib
import pandas as pd


def main():
    # app.py와 같은 폴더에 저장된 학습 모델을 불러옵니다.
    model_path = Path(__file__).with_name("model.joblib")
    model = joblib.load(model_path)

    # 성적을 입력받아 모델이 학습할 때 사용한 열 이름으로 전달합니다.
    g1 = float(input("1차 성적(G1)을 입력하세요: "))
    g2 = float(input("2차 성적(G2)을 입력하세요: "))
    input_data = pd.DataFrame([{"G1": g1, "G2": g2}])

    # 예측한 최종 성적을 20점 만점 기준 소수점 한 자리까지 표시합니다.
    predicted_grade = model.predict(input_data)[0]
    print(f"예상 최종 성적: {predicted_grade:.1f} / 20점")


if __name__ == "__main__":
    main()
