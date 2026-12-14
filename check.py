import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
#model = load_model("facialemotionmodel.h5")#emotiondetectorNew
model = load_model("emotiondetectorNew.h5")#

# Haarcascade file load karen
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Function to preprocess the image
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

# Webcam se input lein
webcam = cv2.VideoCapture(0)
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

while True:
    ret, frame = webcam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (p, q, r, s) in faces:
        try:
            face = gray[q:q+s, p:p+r]
            face = cv2.resize(face, (48, 48))
            face = extract_features(face)
            pred = model.predict(face)
            prediction_label = labels[pred.argmax()]
            cv2.rectangle(frame, (p, q), (p+r, q+s), (255, 0, 0), 2)
            cv2.putText(frame, prediction_label, (p, q-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        except Exception as e:
            print("Error during prediction:", e)

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()
