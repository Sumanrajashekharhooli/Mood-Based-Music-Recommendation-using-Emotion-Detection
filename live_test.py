import cv2
import numpy as np
import webbrowser
import time
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("happy_sad_model.h5")

# Labels
labels = ["happy", "sad"]

# Songs
emotion_to_song = {
    "happy": "https://www.youtube.com/watch?v=ZbZSe6N_BXs",
    "sad": "https://www.youtube.com/watch?v=RBumgq5yVrA"
}

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                     "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
img_size = 128

prediction_done = False
final_emotion = None
wait_started = False
start_time = 0

WAIT_TIME = 30   # 30 seconds

print("Press Q to exit after prediction.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Predict only once
        if not prediction_done:
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (img_size, img_size))
            face = face.astype("float32") / 255.0
            face = np.expand_dims(face, axis=0)

            pred = model.predict(face)[0][0]
            final_emotion = "happy" if pred < 0.5 else "sad"

            print("Predicted Emotion:", final_emotion)

            prediction_done = True
            wait_started = True
            start_time = time.time()

        # Display emotion on screen
        if final_emotion:
            cv2.putText(frame, final_emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        # WAIT 30 SECONDS
        if wait_started:
            elapsed = time.time() - start_time
            remaining = int(WAIT_TIME - elapsed)

            if remaining > 0:
                cv2.putText(frame, f"Song in {remaining} sec",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 255, 0), 2)

            # After 30 seconds → Play song
            if elapsed >= WAIT_TIME:
                print("Playing song...")
                webbrowser.open(emotion_to_song[final_emotion])
                wait_started = False

    cv2.imshow("Emotion Detection (30 sec wait)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
