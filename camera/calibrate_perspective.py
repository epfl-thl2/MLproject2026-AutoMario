import cv2, numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump_model.environment import process_frame

SOURCE = 0 # 0 = first camera; or a URL like "http://192.168.1.20:8080/video" for a phone app
W, H = 256, 240
WIN_W, WIN_H = 960, 540 # starting window size; the windows can also be dragged to resize

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit("Cannot open camera / stream")

# 1) Live preview: press SPACE to freeze a frame, Q to quit
print("Make sure the game is running and the screen is bright. Press SPACE to capture.")
frame = None
live = "live (SPACE = capture, Q = quit)"
cv2.namedWindow(live, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow(live, WIN_W, WIN_H)
while True:
    ret, img = cap.read()
    if not ret:
        continue
    cv2.imshow(live, img)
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

cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow(win, WIN_W, WIN_H)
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

def build_hist_lut(source_gray_u8, reference_gray_u8):
    """Builds a 256-entry uint8 lookup table to match source histogram to reference."""
    src_hist, _ = np.histogram(source_gray_u8.flatten(), 256, [0, 256])
    ref_hist, _ = np.histogram(reference_gray_u8.flatten(), 256, [0, 256])

    src_cdf = src_hist.cumsum() / src_hist.sum()
    ref_cdf = ref_hist.cumsum() / ref_hist.sum()

    return np.interp(src_cdf, ref_cdf, np.arange(256)).astype(np.uint8)

# 5) Build and save histogram matching LUT (requires emu.png captured from the same scene)
emu_path = "emu.png"
if os.path.exists(emu_path):
    emu = cv2.imread(emu_path)

    cam_80 = process_frame(cv2.cvtColor(flat, cv2.COLOR_BGR2RGB)).astype(np.float32)
    emu_80 = process_frame(cv2.cvtColor(emu, cv2.COLOR_BGR2RGB)).astype(np.float32)

    scale = 255.0 if emu_80.max() <= 1.0 else 1.0
    cam_f = cam_80 * scale
    emu_f = emu_80 * scale

    # Save emulator target statistics [mean, std]
    emu_stats = np.array([emu_f.mean(), emu_f.std()], dtype=np.float32)
    np.save("emu_stats.npy", emu_stats)

    # Linearly match camera frame mean & std to emulator target
    cam_matched = (cam_f - cam_f.mean()) * (emu_stats[1] / (cam_f.std() + 1e-6)) + emu_stats[0]
    cam_matched_u8 = np.clip(np.rint(cam_matched), 0, 255).astype(np.uint8)

    cam_u8 = np.clip(np.rint(cam_f), 0, 255).astype(np.uint8)
    emu_u8 = np.clip(np.rint(emu_f), 0, 255).astype(np.uint8)

    preview = np.hstack([emu_u8, cam_u8, cam_matched_u8])
    cv2.imwrite("linear_check_result.png", cv2.resize(preview, (240 * 3, 240), interpolation=cv2.INTER_NEAREST))
    cv2.imshow("Linear Match: Emulator | Raw Cam | Matched Cam", cv2.resize(preview, (240 * 3, 240), interpolation=cv2.INTER_NEAREST))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(f"Skipped LUT generation: '{emu_path}' not found in current directory.")