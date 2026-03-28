from flask import Flask
import cv2
import numpy as np
import threading
import logging

# ✅ STOP Flask request spam logs
log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)

app = Flask(__name__)

latest_cmd = "S"

# ====== HSV (your tuned values) ======
lower = np.array([0, 90, 130])
upper = np.array([179, 255, 255])

kernel = np.ones((5, 5), np.uint8)

lost_count = 0
SEARCH_FRAMES = 60  # ~2 seconds

def vision_loop():
    global latest_cmd, lost_count

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera not opened")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w, _ = frame.shape
        center_x = w // 2

        cmd = "S"

        if contours:
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)

            if area > 400:
                lost_count = 0

                x, y, cw, ch = cv2.boundingRect(c)
                ball_x = x + cw // 2

                cv2.rectangle(frame, (x, y), (x + cw, y + ch), (0, 255, 0), 2)

                if area > 6000:
                    cmd = "S"
                elif ball_x < center_x - 40:
                    cmd = "L"
                elif ball_x > center_x + 40:
                    cmd = "R"
                else:
                    cmd = "F"
            else:
                lost_count += 1
        else:
            lost_count += 1

        # ====== Search then Stop ======
        if lost_count > 0:
            if lost_count < SEARCH_FRAMES:
                cmd = "L"
            else:
                cmd = "S"

        latest_cmd = cmd

        cv2.putText(frame, f"CMD: {latest_cmd}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Laptop Vision", frame)
        cv2.imshow("Mask", mask)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

@app.get("/cmd")
def get_cmd():
    return latest_cmd

if __name__ == "__main__":
    t = threading.Thread(target=vision_loop, daemon=True)
    t.start()

    print("✅ Laptop server running: http://127.0.0.1:5000/cmd")
    app.run(host="0.0.0.0", port=8080)
