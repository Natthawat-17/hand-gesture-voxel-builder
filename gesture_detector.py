import math

def distance(p1, p2):

    return math.sqrt(
        (p1.x - p2.x)**2 +
        (p1.y - p2.y)**2
    )

def is_pinch(landmarks):

    thumb = landmarks[4]
    index = landmarks[8]

    dist = distance(thumb, index)

    if dist < 0.05:
        return True

    return False