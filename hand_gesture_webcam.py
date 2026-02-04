import cv2
import mediapipe as mp
import math

# --- 1. SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# for webcam, static_image_mode=False is faster (uses tracking)
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- 2. GEOMETRY FUNCTIONS (Accurate) ---
def calculate_distance(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

def get_fingers_status(hand_landmarks):
    """
    Returns [Thumb, Index, Middle, Ring, Pinky] as 1 (Open) or 0 (Closed).
    """
    fingers_status = []
    
    # Points: Wrist=0, Thumb Tip=4, Thumb IP=3, Pinky MCP=17
    wrist = hand_landmarks.landmark[0]
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    pinky_mcp = hand_landmarks.landmark[17]

    # --- THUMB LOGIC ---
    # Thumb is open if tip is farther from pinky base than the joint is
    if calculate_distance(thumb_tip, pinky_mcp) > calculate_distance(thumb_ip, pinky_mcp):
        fingers_status.append(1)
    else:
        fingers_status.append(0)

    # --- FINGERS LOGIC ---
    # Fingers are open if TIP is farther from WRIST than PIP joint is
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if calculate_distance(hand_landmarks.landmark[tip], wrist) > \
           calculate_distance(hand_landmarks.landmark[pip], wrist):
            fingers_status.append(1)
        else:
            fingers_status.append(0)
            
    return fingers_status

# --- 3. MAIN WEBCAM LOOP ---
def run_webcam():
    # '0' is usually the default webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to quit.")

    while True:
        # Read a frame from the webcam
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Flip the image horizontally for a "mirror" effect (more natural)
        frame = cv2.flip(frame, 1)

        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = hands.process(frame_rgb)

        gesture_name = ""

        # Draw and Analyze
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get finger status
                fingers = get_fingers_status(hand_landmarks)
                count = fingers.count(1)

                # Identify Gesture
                if count == 0: gesture_name = "Rock"
                elif count == 5: gesture_name = "Paper"
                elif fingers == [1, 0, 0, 0, 0]: gesture_name = "Thumbs Up"
                elif fingers == [0, 1, 0, 0, 0]: gesture_name = "Pointing"
                elif fingers == [0, 1, 1, 0, 0]: gesture_name = "Peace"
                elif fingers == [1, 1, 0, 0, 1]: gesture_name = "Spider-Man"
                elif fingers == [0, 0, 0, 0, 1]: gesture_name = "Pinky Promise"
                else: gesture_name = f"{count} Fingers"

                # Display Text
                cv2.putText(frame, gesture_name, (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show the frame
        cv2.imshow('Hand Gesture Webcam', frame)

        # Exit on 'q' key
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_webcam()