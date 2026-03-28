import cv2
import numpy as np
import requests

# =====================
# ESP32 (can stay even if ESP32 not connected yet)
# =====================
ESP32_IP = "http://192.168.1.50"   # change later

# =====================
# CAMERA
# =====================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Camera not working")
    exit()

# =====================
# HSV VALUES (USE YOUR TUNED NIGHT VALUES)
# =====================
lower = np.array([0, 90, 130])
upper = np.array([179, 255, 255])

# =====================
# MORPHOLOGY
# =====================
kernel = np.ones((7, 7), np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # =====================
    # MASK + CLEANING
    # =====================
    mask = cv2.inRange(hsv, lower, upper)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    #mask = cv2.erode(mask, None, iterations=1)

    # =====================
    # CONTOURS
    # =====================
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w, _ = frame.shape
    center_x = w // 2

    command = "S"   # default STOP

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        # ignore noise
        if area > 400:
            x, y, cw, ch = cv2.boundingRect(c)
            ball_x = x + cw // 2

            cv2.rectangle(frame, (x, y), (x + cw, y + ch), (0, 255, 0), 2)
            cv2.circle(frame, (ball_x, y + ch // 2), 5, (255, 0, 0), -1)

            # =====================
            # DECISION LOGIC
            # =====================
            if area > 8000:
                command = "S"        # ball close → catch
            elif ball_x < center_x - 40:
                command = "L"
            elif ball_x > center_x + 40:
                command = "R"
            else:
                command = "F"
    else:
        command = "L"   # search when ball not found

    # =====================
    # SEND TO ESP32
    # =====================
    try:
        requests.get(ESP32_IP + "/?cmd=" + command, timeout=0.05)
    except:
        pass

    # =====================
    # DISPLAY
    # =====================
    cv2.line(frame, (center_x, 0), (center_x, h), (255, 255, 0), 2)
    cv2.putText(frame, f"CMD: {command}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Ball Tracker", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
