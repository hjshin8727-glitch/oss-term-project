import cv2

def scan_document(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None:
        print("이미지를 불러올 수 없습니다. 파일 이름을 확인하세요.")
        return

    # 1. 흑백 변환 및 노이즈 제거
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. 적응형 이진화(Adaptive Threshold)로 그림자 제거 및 글자 선명화
    scanned = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )

    cv2.imwrite(output_path, scanned)
    print(f"문서 스캔 보정 완료! 저장 위치: {output_path}")

if __name__ == "__main__":
    scan_document("input_doc.jpg", "output_scan.jpg")