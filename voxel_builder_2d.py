import cv2
import mediapipe as mp

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# เปิดกล้อง
cap = cv2.VideoCapture(0)

# โลกของ block
world = {}

# กัน spam pinch
pinch_state = False

# ขนาด block
cell_size = 40
smooth_x = 0
smooth_y = 0

smooth_factor = 0.3
while True:

    ret, frame = cap.read()
    if not ret:
        break

    #frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            thumb_tip = hand.landmark[4]
            index_tip = hand.landmark[8]

            # แปลงตำแหน่งนิ้ว → pixel
            raw_x = int(index_tip.x * w)
            raw_y = int(index_tip.y * h)

            smooth_x = smooth_x + (raw_x - smooth_x) * smooth_factor
            smooth_y = smooth_y + (raw_y - smooth_y) * smooth_factor

            cx = int(smooth_x)
            cy = int(smooth_y)

            # cursor ที่นิ้ว
            cv2.circle(frame, (raw_x, raw_y), 5, (255,0,0), -1)
            cv2.circle(frame, (cx, cy), 10, (0,0,255), -1)

            # คำนวณระยะ pinch
            dx = thumb_tip.x - index_tip.x
            dy = thumb_tip.y - index_tip.y
            distance = (dx*dx + dy*dy) ** 0.5

            if distance < 0.05:

                if not pinch_state:

                    block_x = cx // cell_size
                    block_y = cy // cell_size
                    block_z = 0

                    world[(block_x, block_y, block_z)] = True

                    pinch_state = True

            else:
                pinch_state = False

    # วาด block ทั้งหมด
    for (bx, by, bz) in world:

        x = bx * cell_size
        y = by * cell_size

        cv2.rectangle(
            frame,
            (x, y),
            (x + cell_size, y + cell_size),
            (0,255,0),
            -1
        )

    cv2.imshow("Voxel Builder", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()