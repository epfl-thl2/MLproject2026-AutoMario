from collections import deque
import cv2
import numpy as np
import torch


class CameraToMarioNetPipeline:

  def __init__(self, rms_mean=0.0, rms_std=255.0, frame_skip=4):
    self.rms_mean = rms_mean
    self.rms_std = rms_std
    self.frame_skip = frame_skip

    # Standard NES resolution (256x240) as intermediate target before 80x80 resize
    self.dst_points = np.array(
        [[0, 0], [256, 0], [256, 240], [0, 240]], dtype=np.float32
    )

    # CLAHE normalizes local contrast (kills screen glare and washed-out blacks)
    self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    self.frame_stack = deque(maxlen=4)
    self.last_valid_corners = None
    self.frame_counter = 0

  @staticmethod
  def order_corners(pts):
    """
        Orders 4 arbitrary points consistently as:
        [top-left, top-right, bottom-right, bottom-left]
        """
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left has smallest (x + y)
    rect[2] = pts[np.argmax(s)]  # Bottom-right has largest (x + y)

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right has smallest (y - x)
    rect[3] = pts[np.argmax(diff)]  # Bottom-left has largest (y - x)
    return rect

  def warp_and_clean(self, bgr_frame, corners):
    # 1. Perspective Transform (straightens tilted camera view into 256x240)
    ordered_src = self.order_corners(corners)
    matrix = cv2.getPerspectiveTransform(ordered_src, self.dst_points)
    warped = cv2.warpPerspective(
        bgr_frame, matrix, (256, 240), flags=cv2.INTER_LINEAR
    )

    # 2. Convert to Grayscale
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # 3. Denoise LCD moiré patterns & sensor grain while keeping sprite edges sharp
    # Bilateral filter smooths flat background colors (sky/walls) without blurring Mario/Goombas
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)

    # 4. Local Contrast Equalization (fixes washed-out monitor brightness/glare)
    contrasted = self.clahe.apply(denoised)

    # 5. Downscale to 80x80 using INTER_AREA (prevents pixel aliasing)
    resized = cv2.resize(contrasted, (80, 80), interpolation=cv2.INTER_AREA)

    # 6. Normalize to float32 matching your training distribution
    normalized = (resized.astype(np.float32) - self.rms_mean) / (
        self.rms_std + 1e-8
    )
    return normalized, resized  # Returns normalized float + uint8 preview

  def step(self, bgr_frame, yolo_corners=None):
    """
        Call this on every camera frame.
        Returns `(state_tensor, preview_uint8)` every `frame_skip` frames, else `(None, None)`.
        """
    # Fallback to last known corners if YOLO misses a single frame
    if yolo_corners is not None and len(yolo_corners) == 4:
      self.last_valid_corners = yolo_corners

    if self.last_valid_corners is None:
      return None, None  # Waiting for first YOLO detection

    self.frame_counter += 1
    if self.frame_counter % self.frame_skip != 0:
      return None, None

    norm_frame, preview_80x80 = self.warp_and_clean(
        bgr_frame, self.last_valid_corners
    )

    # Populate 4-frame buffer on first valid detection
    while len(self.frame_stack) < 4:
      self.frame_stack.append(norm_frame)
    self.frame_stack.append(norm_frame)

    # Stack into shape (1, 4, 80, 80) float32 tensor
    state = np.stack(self.frame_stack, axis=0)[None, ...].astype(np.float32)
    state_tensor = torch.from_numpy(state)

    return state_tensor, preview_80x80