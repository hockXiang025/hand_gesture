import cv2
import mediapipe as mp
import math
import tkinter as tk
from tkinter import filedialog
import sys

# --- 1. SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configure for static images
hands = mp_hands.Hands(
    static_image_mode=True, 
    max_num_hands=1,
    min_detection_confidence=0.5
)

# --- 2. GEOMETRY FUNCTIONS (ACCURATE) ---

def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two landmarks."""
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

def get_fingers_status(hand_landmarks):
    """
    Returns a list of 5 status codes [Thumb, Index, Middle, Ring, Pinky]
    1 = Open, 0 = Closed
    Uses distance from wrist to determine if a finger is curled.
    """
    fingers_status = []
    
    # Landmark IDs: Wrist=0, Thumb Tip=4, Thumb IP=3, Pinky MCP=17
    wrist = hand_landmarks.landmark[0]
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    pinky_mcp = hand_landmarks.landmark[17]

    # --- THUMB LOGIC ---
    # Check if Thumb Tip is farther from Pinky Base than the Joint is.
    if calculate_distance(thumb_tip, pinky_mcp) > calculate_distance(thumb_ip, pinky_mcp):
        fingers_status.append(1)
    else:
        fingers_status.append(0)

    # --- FINGERS LOGIC (Index, Middle, Ring, Pinky) ---
    # Check if Tip is farther from Wrist than the PIP Joint is.
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        tip_point = hand_landmarks.landmark[tip]
        pip_point = hand_landmarks.landmark[pip]
        
        if calculate_distance(tip_point, wrist) > calculate_distance(pip_point, wrist):
            fingers_status.append(1)
        else:
            fingers_status.append(0)
            
    return fingers_status

# --- 3. MAIN PROCESSING FUNCTION ---

def select_and_process():
    # --- STEP A: OPEN FILE DIALOG ---
    # Create a hidden root window for tkinter
    root = tk.Tk()
    root.withdraw()

    print("Opening file selection window...")
    file_path = filedialog.askopenfilename(
        title="Select a Hand Gesture Image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
    )

    if not file_path:
        print("No file selected.")
        return

    # --- STEP B: LOAD IMAGE ---
    image = cv2.imread(file_path)
    if image is None:
        print("Error: Could not read image.")
        return

    # Convert to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # --- STEP C: DETECT HANDS ---
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            # Draw landmarks
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get finger status [Thumb, Index, Middle, Ring, Pinky]
            fingers = get_fingers_status(hand_landmarks)
            count = fingers.count(1)
            
            # --- IDENTIFY GESTURE ---
            gesture = "Unknown"
            
            if count == 0: gesture = "Rock / Fist"
            elif count == 5: gesture = "Paper / Open"
            elif fingers == [1, 0, 0, 0, 0]: gesture = "Thumbs Up"
            elif fingers == [0, 1, 0, 0, 0]: gesture = "Pointing"
            elif fingers == [0, 1, 1, 0, 0]: gesture = "Peace"
            elif fingers == [1, 1, 0, 0, 1]: gesture = "Spider-Man"
            elif fingers == [0, 0, 0, 0, 1]: gesture = "Pinky Promise"
            else: gesture = f"{count} Fingers"

            print(f"Detected: {gesture} (Fingers: {fingers})")

            # Draw Text on Image
            cv2.putText(image, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0, 255, 0), 2, cv2.LINE_AA)
            
    else:
        print("No hand detected.")

    # --- STEP D: SHOW RESULT ---
    # Resize if too big
    h, w, c = image.shape
    if h > 800:
        scale = 800 / h
        image = cv2.resize(image, (int(w*scale), int(h*scale)))

    cv2.imshow("Hand Gesture Result", image)
    print("Press any key on the image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    select_and_process()