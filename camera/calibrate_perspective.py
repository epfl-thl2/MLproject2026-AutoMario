import cv2, numpy as np

SOURCE = 2   # 0 = first camera; or a URL like "http://192.168.1.20:8080/video" for a phone app
W, H = 256, 240

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit("Cannot open camera / stream")

# 1) Live preview: press SPACE to freeze a frame, Q to quit
print("Make sure the game is running and the screen is bright. Press SPACE to capture.")
frame = None
while True:
    ret, img = cap.read()
    if not ret:
        continue
    cv2.imshow("live (SPACE = capture, Q = quit)", img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        frame = img.copy()
        break
    if key == ord("q"):
        raise SystemExit
cap.release()
cv2.destroyAllWindows()
cv2.imwrite("calib_frame.png", frame)

# 2) Click the 4 corners of the GAME PICTURE (not the monitor bezel)
#    Order: top-left, top-right, bottom-right, bottom-left
points = []
win = "click corners: TL, TR, BR, BL  (R = reset)"
view = frame.copy()

def redraw():
    global view
    view = frame.copy()
    for i, (x, y) in enumerate(points):
        cv2.circle(view, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(view, str(i + 1), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if len(points) > 1:
        cv2.polylines(view, [np.array(points, np.int32)], len(points) == 4,
                      (0, 255, 255), 1)

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        redraw()

cv2.namedWindow(win)
cv2.setMouseCallback(win, on_click)
while True:
    cv2.imshow(win, view)
    key = cv2.waitKey(30) & 0xFF
    if key == ord("r"):
        points.clear()
        redraw()
    if key == ord("q"):
        raise SystemExit
    if len(points) == 4 and key in (13, ord(" ")):   # Enter or SPACE to confirm
        break
cv2.destroyAllWindows()

# 3) Compute and save M
src = np.array(points, dtype=np.float32)
dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
M = cv2.getPerspectiveTransform(src, dst)
np.save("M.npy", M)
print("Saved M.npy")

# 4) Check the result
flat = cv2.warpPerspective(frame, M, (W, H), flags=cv2.INTER_AREA)
cv2.imwrite("flat_check.png", flat)
cv2.imshow("flattened (should look like an emulator frame)",
           cv2.resize(flat, (W * 3, H * 3), interpolation=cv2.INTER_NEAREST))
cv2.waitKey(0)
cv2.destroyAllWindows()