import cv2
import mediapipe as mp
import math
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            for id, lm in enumerate(hand.landmark):

                h, w, c = frame.shape

                x = int(lm.x * w)
                y = int(lm.y * h)

                cv2.circle(frame, (x,y), 5, (0,255,0), -1)
    
    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) == 27:
        break