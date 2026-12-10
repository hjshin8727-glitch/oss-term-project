import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

img = cv2.imread('sample.jpg')

if img is None:
    print("이미지를 찾을 수 없습니다. sample.jpg 파일이 같은 폴더에 있는지 확인하세요.")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

mosaic_rate = 15
for (x, y, w, h) in faces:
    face_img = img[y:y+h, x:x+w]
    face_img = cv2.resize(face_img, (w // mosaic_rate, h // mosaic_rate))
    face_img = cv2.resize(face_img, (w, h), interpolation=cv2.INTER_AREA)
    img[y:y+h, x:x+w] = face_img

cv2.imwrite('result.jpg', img)
print(f"총 {len(faces)}명의 얼굴을 찾아 모자이크 처리 완료! (result.jpg 저장됨)")

cv2.imshow('Mosaic Result', img)
cv2.waitKey(0)
cv2.destroyAllWindows()