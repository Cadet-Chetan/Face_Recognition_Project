import cv2

# Load the pre-trained face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Open webcam
video_cap = cv2.VideoCapture(0)

while True:
    ret, frame = video_cap.read()
    
    if not ret:
        print("Failed to capture video")
        break

    # Convert frame to grayscale (better for face detection)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))

    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

    # Show the video stream with face detection
    cv2.imshow("Face Detection", frame)

    # Press "q" to exit
    if cv2.waitKey(10) == ord("q"):
        break

# Release the webcam and close all OpenCV windows
video_cap.release()
cv2.destroyAllWindows()
