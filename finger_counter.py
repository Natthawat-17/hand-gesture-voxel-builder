import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# index ปลายนิ้ว
tip_ids = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    total_fingers = 0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            lm_list = []

            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            # 👍 นิ้วโป้ง (แกน X)
            if lm_list[tip_ids[0]][1] > lm_list[tip_ids[0] - 1][1]:
                total_fingers += 1

            # ✋ นิ้วที่เหลือ (แกน Y)
            for i in range(1, 5):
                if lm_list[tip_ids[i]][2] < lm_list[tip_ids[i] - 2][2]:
                    total_fingers += 1

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # แสดงจำนวนที่นับได้
    cv2.rectangle(img, (20, 20), (200, 120), (0, 0, 0), -1)
    cv2.putText(img, f'Fingers: {total_fingers}', (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow("Finger Counter", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()