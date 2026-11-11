import cv2

#open the 
camera=cv2.VideoCapture(0)

#check if the camera opened
if not camera.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    #read a frame from the camera
    ret,frame=camera.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    #display frames in a window named 'live'
    cv2.imshow('live stream',frame)

    #wait then check if 'q' is pressed to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#release the camera and close all windows
camera .release()
cv2.destroyAllWindows()