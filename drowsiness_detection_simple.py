import cv2
import mediapipe as mp
import time
from scipy.spatial import distance
from playsound import playsound
import threading

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

# Indices for left and right eyes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Function to compute eye aspect ratio
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Alarm control
alarm_on = False
def play_alarm():
    global alarm_on
    while alarm_on:
        playsound("alarm.mp3")

# Main loop
cap = cv2.VideoCapture(0)
closed_time = 0
eye_closed_threshold = 0.25
alarm_started = False

while True:
    success, frame = cap.read()
    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0].landmark
        ih, iw, _ = frame.shape

        # Get left and right eye landmarks
        left_eye = [(int(face_landmarks[i].x * iw), int(face_landmarks[i].y * ih)) for i in LEFT_EYE]
        right_eye = [(int(face_landmarks[i].x * iw), int(face_landmarks[i].y * ih)) for i in RIGHT_EYE]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        # Draw eyes only
        for pt in left_eye + right_eye:
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)

        # Check for drowsiness
        if avg_ear < eye_closed_threshold:
            if closed_time == 0:
                closed_time = time.time()
            elif time.time() - closed_time > 5 and not alarm_on:
                alarm_on = True
                alarm_thread = threading.Thread(target=play_alarm)
                alarm_thread.start()
                cv2.putText(frame, "DROWSINESS ALERT!", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        else:
            closed_time = 0
            if alarm_on:
                alarm_on = False  # This will stop the alarm thread

    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
