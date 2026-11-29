import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
from pathlib import Path

#Load mediapipe face landmarker model
baseoptions = mp.tasks.BaseOptions
facelandmarker = mp.tasks.vision.FaceLandmarker
facelandmarkeroptions = mp.tasks.vision.FaceLandmarkerOptions
runningmode = mp.tasks.vision.RunningMode

#paths
model_path = Path(__file__).parent / "models" / "face_landmarker.task"
alarm_path = Path(__file__).parent / "warning sound" / "warningsound.wav"


base_options = baseoptions(
    model_asset_path=str(model_path)
)

options = facelandmarkeroptions(
    base_options=base_options,
    running_mode=runningmode.VIDEO,
    num_faces=1
)

#calculate distance (linear distance)
def calculate_distance(p1,p2):
    return np.linalg.norm(p1-p2)

#Calculate Eye Aspect Ratio (EAR)

def calculate_ear(landmarks, eye_indices, width, height):
    points=[]
    for index in eye_indices:
        landmark=landmarks[index]

        x=landmark.x * width
        y=landmark.y * height
        points.append(np.array([x,y]))

    #vertical distances
    vert1=calculate_distance(points[1],points[5])
    vert2=calculate_distance(points[2],points[4])

    #horizontal distance
    horz=calculate_distance(points[0],points[3])

    ear=(vert1 + vert2) / (2 * horz)

    return ear

alarm_playing = False
#Start the alarm
def start_alarm():
    global alarm_playing
    if not alarm_playing and alarm_path.exists():
        winsound.PlaySound(
            str(alarm_path),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
        )
        alarm_playing = True

#Stop alarm
def stop_alarm():
    global alarm_playing
    if alarm_playing:
        winsound.PlaySound(
            None,
            0
        )
        alarm_playing=False


#Detect facial landmarks and calculate EAR

right_eye_indices=[33,160,158,133,153,144]
left_eye_indices=[362,385,387,263,373,380]

#mesurements
EAR_THRESHOLD=0.25
time_closure_limit=1.5
closed_start_time=None

#capture one frame using OpenCV

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open camera.")
    exit()

if not alarm_path.exists():
    print("Warning: Alarm sound file not found:", alarm_path)

start_time = time.perf_counter()
last_timestamp_ms = -1

try:

    with facelandmarker.create_from_options(options) as landmarker:
        while True:
            #read a frame from the camera
            ret,frame = camera.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            height,width,channels=frame.shape

            #convert the frame to RGB
            rgb_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

            #convert the frame to mediapipe image format
            mp_image=mp.Image(
                image_format = mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            #timestamp in milliseconds
            #timestamp_ms=int((time.monotonic() - start_time) * 1000)
            timestamp_ms = int((time.perf_counter() - start_time) * 1000)
            
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1

            last_timestamp_ms = timestamp_ms

            #detect facial landmarks
            result=landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if result.face_landmarks:
                
                landmarks = result.face_landmarks[0]

                # Calculate EAR for both eyes
                right_ear = calculate_ear(landmarks, right_eye_indices, width, height)

                left_ear = calculate_ear(landmarks, left_eye_indices, width, height)

                average_ear = (right_ear + left_ear) / 2

                 # Determine eye status
                if average_ear < EAR_THRESHOLD:

                    if closed_start_time is None:
                        closed_start_time = time.monotonic()

                    closed_duration = time.monotonic() - closed_start_time

                    if closed_duration >= time_closure_limit:
                        status = "WARNING: PROLONGED EYE CLOSURE"
                        color = (0, 0, 255)
                        start_alarm()

                else:
                    closed_start_time = None
                    status = "Eyes Opened"
                    color = (0, 255, 0)
                    stop_alarm()

                # Display EAR
                cv2.putText(
                    frame,
                    f"EAR: {average_ear:.3f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                # Display eye status
                cv2.putText(
                    frame,
                    status,
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                # Display the frame
                for index in right_eye_indices + left_eye_indices:

                    x = int(landmarks[index].x * width)
                    y = int(landmarks[index].y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        2,
                        (0, 255, 0),
                        -1
                    )

            else:
                closed_start_time = None
                
                start_alarm()
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # Display webcam
            cv2.imshow("AwakeDrive - Live Monitoring", frame)

            # Press Q to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    camera.release()
    cv2.destroyAllWindows()