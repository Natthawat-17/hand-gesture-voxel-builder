import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

world = {}
pinch_state = False
cell_size = 50
smooth_x = 0.0
smooth_y = 0.0
smooth_factor = 0.35

def project_block(bx, by, bz, cell_size, offset_x=220, offset_y=180):
    px = bx * cell_size + bz * (cell_size // 2)
    py = by * cell_size - bz * (cell_size // 2)
    return int(px + offset_x), int(py + offset_y)


def draw_block(frame, bx, by, bz, cell_size):
    px, py = project_block(bx, by, bz, cell_size)
    s = cell_size
    dx = 12
    top = [(px, py), (px + s, py), (px + s - dx, py - dx), (px - dx, py - dx)]
    left = [(px, py), (px - dx, py - dx), (px - dx, py + s - dx), (px, py + s)]
    right = [(px + s, py), (px + s - dx, py - dx), (px + s - dx, py + s - dx), (px + s, py + s)]

    cv2.fillPoly(frame, [np.array(left, dtype=np.int32)], (90, 160, 255))
    cv2.fillPoly(frame, [np.array(right, dtype=np.int32)], (80, 130, 240))
    cv2.fillPoly(frame, [np.array(top, dtype=np.int32)], (170, 220, 255))
    cv2.polylines(frame, [np.array(top, dtype=np.int32)], True, (30, 50, 110), 1)
    cv2.polylines(frame, [np.array(left, dtype=np.int32)], True, (30, 50, 110), 1)
    cv2.polylines(frame, [np.array(right, dtype=np.int32)], True, (30, 50, 110), 1)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            thumb_tip = hand.landmark[4]
            index_tip = hand.landmark[8]

            raw_x = int(index_tip.x * w)
            raw_y = int(index_tip.y * h)
            smooth_x += (raw_x - smooth_x) * smooth_factor
            smooth_y += (raw_y - smooth_y) * smooth_factor
            cx, cy = int(smooth_x), int(smooth_y)

            cv2.circle(frame, (raw_x, raw_y), 5, (0, 255, 0), -1)
            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)

            dx = thumb_tip.x - index_tip.x
            dy = thumb_tip.y - index_tip.y
            distance = (dx * dx + dy * dy) ** 0.5
            block_z = int(max(0, min(8, -index_tip.z * 8)))
            block_x = (cx - 180) // cell_size
            block_y = (cy - 80) // cell_size

            if distance < 0.05:
                if not pinch_state:
                    world[(block_x, block_y, block_z)] = True
                    pinch_state = True
            else:
                pinch_state = False

    sort_order = sorted(world.keys(), key=lambda p: (p[0] + p[1] + p[2], p[2], p[1], p[0]))
    for (bx, by, bz) in sort_order:
        draw_block(frame, bx, by, bz, cell_size)

    cv2.putText(frame, 'Pinch to place. ESC to exit.', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow('Voxel Builder 3D', frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
