# Group 1: Initialization[]
import cv2
import numpy as np
from keras.models import load_model

# Load pre-trained emotion recognition model
model = load_model('emotion_detection_model.h5') #note: Contributes the core intelligence by loading the pre-trained neural network model responsible for classifying emotions from facial images.

# Define emotion labels
emotion_labels = ['Fear', 'Disgust', 'Surprise', 'Happy', 'Neutral', 'Angry', 'Sad'] #note: Contributes the mapping of the model's numerical output (index) to a human-readable emotion string for display.

# Initialize video capture
video_capture = cv2.VideoCapture(0) #note: Contributes the ability to access and retrieve live video frames from the computer's default webcam.

#note: Contributes the face detection mechanism by loading the pre-trained Haar Cascade classifier XML file. This is crucial for locating faces in the video stream.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ----------------------------------------------------------------------------------------------------

# Group 2: Main Processing Loop
while True:
    # Capture frame-by-frame
    ret, frame = video_capture.read() #note: Contributes the continuous input data stream by repeatedly capturing the next frame from the camera.

    # Check if frame is captured successfully
    if not ret:
        print("Failed to capture frame. Exiting...")
        break #note: Contributes program stability by handling errors (e.g., camera disconnection) and providing an exit path.

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #note: Contributes efficiency by converting the color frame to grayscale, which is a required input for the Haar Cascade face detection.

    # Detect face in the frame
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5) #note: Contributes the critical step of locating faces in the current frame and providing their bounding box coordinates (x, y, w, h).

    # ----------------------------------------------------------------------------------------------------

    # Group 3: Emotion Recognition and Overlay
    for (x, y, w, h) in faces: #note: Contributes iteration, ensuring the subsequent processing steps (cropping, resizing, prediction, and drawing) are applied to *every* detected face.
        # Extract the region of interest (ROI)
        roi_gray = gray_frame[y:y+h, x:x+w] #note: Contributes frame preparation by isolating the face region (ROI) from the full image.
        roi_gray = cv2.resize(roi_gray, (48, 48)) #note: Contributes standardization by resizing the face ROI to the exact 48x48 pixel input size required by the emotion model.
        roi_gray = roi_gray.astype('float32') / 255.0 #note: Contributes data scaling by normalizing pixel values to the 0-1 range, which is essential for proper model inference.
        roi_gray = np.expand_dims(roi_gray, axis=0) #note: Contributes reshaping for the model's batch dimension.
        roi_gray = np.expand_dims(roi_gray, axis=-1) #note: Contributes reshaping for the model's channel dimension (grayscale), making the input compatible with the Keras model.

        # Predict emotion
        predictions = model.predict(roi_gray) #note: Contributes the core result by running the pre-processed face image through the deep learning model to get emotion probabilities.
        emotion_index = np.argmax(predictions) #note: Contributes the final classification by selecting the emotion with the highest probability.
        emotion = emotion_labels[emotion_index] #note: Contributes the readable output by fetching the corresponding emotion label.

        # Draw rectangle around the face and display emotion
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2) #note: Contributes the visual feedback by drawing a bounding box on the face in the original color frame.
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2) #note: Contributes the result display by overlaying the predicted emotion text on the frame.

    # Apply filters
    frame = cv2.GaussianBlur(frame, (15, 15), 0) #note: Contributes a post-processing visual effect by applying a blur filter to the entire displayed frame.

    # Display the resulting frame
    cv2.imshow('Emotion Recognition', frame) #note: Contributes the user interface by displaying the final, processed video frame to the user.

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break #note: Contributes user control, allowing the user to gracefully terminate the video stream.

# ----------------------------------------------------------------------------------------------------

# Group 4: Cleanup
# Release the capture and close windows
video_capture.release() #note: Contributes resource management by properly closing the camera hardware connection so other programs can use it.
cv2.destroyAllWindows() #note: Contributes proper termination by closing all graphical windows created by OpenCV.
