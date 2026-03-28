import cv2
import numpy as np
import requests

# 🔴 Put your Wokwi ESP32 IP here
ESP32_IP = "http://10.10.0.2"

# Camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Camera not opened")
    exit()

# ====== HSV VALUES (Night tuned values you found) ======
lower = np.array([0, 90, 130])
upper = np.array([179, 255, 255])

# ====== Morphology Kernel ======
kernel = np.ones((5, 5), np.uint8)

last_cmd = None  # to avoid sending same cmd repeatedly

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Mask + cleaning
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w, _ = frame.shape
    center_x = w // 2

    cmd = "S"  # default stop

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        # Detect far ball too
        if area > 400:
            x, y, cw, ch = cv2.boundingRect(c)
            ball_x = x + cw // 2

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + cw, y + ch), (0, 255, 0), 2)
            cv2.circle(frame, (ball_x, y + ch // 2), 5, (255, 0, 0), -1)

            # Robot decision logic
            if area > 6000:
                cmd = "S"  # ball close
            elif ball_x < center_x - 40:
                cmd = "L"
            elif ball_x > center_x + 40:
                cmd = "R"
            else:
                cmd = "F"
    else:
        cmd = "L"  # search

    # Send command only if changed
    if cmd != last_cmd:
        try:
            requests.get(f"{ESP32_IP}/?cmd={cmd}", timeout=0.2)
            print("Sent:", cmd)
        except:
            print("ESP32 not reachable")
        last_cmd = cmd

    # Display
    cv2.line(frame, (center_x, 0), (center_x, h), (255, 255, 0), 2)
    cv2.putText(frame, f"CMD: {cmd}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Ball Tracker", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
