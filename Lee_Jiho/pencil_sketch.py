import os
import cv2
import numpy as np


def imread_safe(image_path: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")

    with open(image_path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"이미지 디코딩에 실패했습니다: {image_path}")
    return img


def imwrite_safe(output_path: str, img) -> None:
    ext = os.path.splitext(output_path)[1] or ".png"
    success, encoded = cv2.imencode(ext, img)
    if not success:
        raise RuntimeError(f"이미지 저장에 실패했습니다: {output_path}")

    with open(output_path, "wb") as f:
        f.write(encoded.tobytes())


def to_pencil_sketch(input_path: str, output_path: str) -> None:
    # 1. 한글 경로·PNG/JPG 상관없이 원본 이미지 불러오기
    img = imread_safe(input_path)

    # 2. 흑백 변환 -> 반전 -> 블러 -> 컬러 닷지(연필 스케치 효과)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), sigmaX=0, sigmaY=0)
    inverted_blurred = 255 - blurred
    sketch = cv2.divide(gray, inverted_blurred, scale=256.0)

    # 3. 결과 이미지 저장
    imwrite_safe(output_path, sketch)
    print(f"연필 스케치 저장 완료: {output_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # input.jpg 또는 input.png 중 존재하는 파일을 자동으로 찾음
    candidates = [
        os.path.join(base_dir, "input.png"),
        os.path.join(base_dir, "input.jpg"),
    ]
    input_file = next((p for p in candidates if os.path.exists(p)), candidates[0])
    output_file = os.path.join(base_dir, "output_sketch.png")

    to_pencil_sketch(input_file, output_file)