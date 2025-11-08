import cv2
import os

# --- Step 1: Get absolute paths ---
current_dir = os.getcwd()
cascade_path = os.path.join(current_dir, "haarcascade_eye.xml")
image_path = os.path.join(current_dir, "test_image.jpg")

# --- Step 2: Load Haar Cascade ---
eye_cascade = cv2.CascadeClassifier(cascade_path)
if eye_cascade.empty():
    print(f"❌ Error: Could not load Haar cascade file from {cascade_path}")
    exit()

# --- Step 3: Read the image ---
img = cv2.imread(image_path)
if img is None:
    print(f"❌ Error: Could not load image from {image_path}")
    exit()

# --- Step 4: Convert to grayscale (required for detection) ---
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- Step 5: Detect eyes ---
eyes = eye_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

# --- Step 6: Draw rectangles around detected eyes ---
for (x, y, w, h) in eyes:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# --- Step 7: Display and save output ---
cv2.imshow("Detected Eyes", img)
cv2.imwrite(os.path.join(current_dir, "output.jpg"), img)

print(f"✅ Detected {len(eyes)} eyes.")
print("📁 Result saved as 'output.jpg' in your project folder.")
print("🔒 Press any key in the image window to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()
