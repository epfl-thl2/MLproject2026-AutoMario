import cv2


DROIDCAM_INDEX = 10 # To change according to setup 

cap = cv2.VideoCapture(DROIDCAM_INDEX)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Always read the newest frame

if not cap.isOpened():
  raise RuntimeError(
      f"Cannot open /dev/video{DROIDCAM_INDEX}. Check `ls /dev/video*`."
  )

while True:
  ret, frame = cap.read()
  if not ret:
    continue

  cv2.imshow("DroidCam Linux USB", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()