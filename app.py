from pathlib import Path

import joblib
import pandas as pd


def predict_grade(model, g1, g2):
    # 학습에 사용한 열 이름 G1, G2에 맞춰 성적을 전달합니다.
    input_data = pd.DataFrame([{"G1": g1, "G2": g2}])
    return model.predict(input_data)[0]


def main():
    # app.py와 같은 폴더에 저장된 학습 모델을 불러옵니다.
    model_path = Path(__file__).with_name("model.joblib")
    model = joblib.load(model_path)

    print("메뉴를 선택하세요.")
    print("1. 성적 예측")
    print("2. 두 성적 조합 비교")
    print("3. 목표 점수까지 남은 점수 확인")
    choice = input("선택 (1, 2 또는 3): ").strip()

    if choice == "1":
        g1 = float(input("1차 성적(G1)을 입력하세요: "))
        g2 = float(input("2차 성적(G2)을 입력하세요: "))
        predicted_grade = predict_grade(model, g1, g2)
        print(f"예상 최종 성적: {predicted_grade:.1f} / 20점")
    elif choice == "2":
        print("A 조합의 성적을 입력하세요.")
        a_g1 = float(input("1차 성적(G1): "))
        a_g2 = float(input("2차 성적(G2): "))
        print("B 조합의 성적을 입력하세요.")
        b_g1 = float(input("1차 성적(G1): "))
        b_g2 = float(input("2차 성적(G2): "))

        a_grade = predict_grade(model, a_g1, a_g2)
        b_grade = predict_grade(model, b_g1, b_g2)
        score_difference = abs(a_grade - b_grade)

        print(f"A 조합 예상 최종 성적: {a_grade:.1f} / 20점")
        print(f"B 조합 예상 최종 성적: {b_grade:.1f} / 20점")
        print(f"두 예측의 점수 차이: {score_difference:.1f}점")
    elif choice == "3":
        g1 = float(input("1차 성적(G1)을 입력하세요: "))
        g2 = float(input("2차 성적(G2)을 입력하세요: "))
        target_grade = float(input("목표 최종 성적을 입력하세요: "))
        predicted_grade = predict_grade(model, g1, g2)

        print(f"예상 최종 성적: {predicted_grade:.1f} / 20점")
        if predicted_grade >= target_grade:
            print("예상 점수가 목표에 도달했어요")
        else:
            points_remaining = target_grade - predicted_grade
            print(f"목표까지 {points_remaining:.1f}점 부족합니다.")
    else:
        print("잘못된 선택입니다. 1, 2 또는 3을 입력해 주세요.")


if __name__ == "__main__":
    main()
