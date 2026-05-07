from scipy.spatial import distance
from imutils import face_utils
from pygame import mixer
import imutils
import dlib
import cv2


mixer.init()
mixer.music.load("music.wav")

def eye_aspect_ratio(eye):
	A = distance.euclidean(eye[1], eye[5])
	B = distance.euclidean(eye[2], eye[4])
	C = distance.euclidean(eye[0], eye[3])
	ear = (A + B) / (2.0 * C)
	return ear
	
thresh = 0.23
frame_check = 20
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
cap=cv2.VideoCapture(0)
flag=0
while True:
	ret, frame=cap.read()
	frame = imutils.resize(frame, width=450)
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	clahe = cv2.createCLAHE(clipLimit=2.0)
	gray = clahe.apply(gray)
	subjects = detect(gray, 0)
	for subject in subjects:
		shape = predict(gray, subject)
		shape = face_utils.shape_to_np(shape)
		leftEye = shape[lStart:lEnd]
		rightEye = shape[rStart:rEnd]
		leftEAR = eye_aspect_ratio(leftEye)
		rightEAR = eye_aspect_ratio(rightEye)
		ear = (leftEAR + rightEAR) / 2.0
  
		# Mouth detection
		(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["mouth"]
		mouth = shape[mStart:mEnd]

		# MAR calculation
		A = distance.euclidean(mouth[2], mouth[10])
		B = distance.euclidean(mouth[4], mouth[8])
		C = distance.euclidean(mouth[0], mouth[6])
		mar = (A + B) / (2.0 * C)

		leftEyeHull = cv2.convexHull(leftEye)
		rightEyeHull = cv2.convexHull(rightEye)
		cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
		cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
		# ALERT if eyes are closed OR if yawning
		if ear < thresh or mar > 0.6:
			flag += 1
			print(flag)
			if flag >= frame_check:
				cv2.putText(frame, "**************** ALERT! ****************", (10, 30),
							cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
				cv2.putText(frame, "**************** ALERT! ****************", (10, 325),
							cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

				# alarm (plays only once)
				if not mixer.music.get_busy():
					mixer.music.play()
		else:
			flag = 0

		# Display EAR and MAR values on screen
		cv2.putText(frame, f"EAR: {ear:.2f}", (10, 60),
				cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
		cv2.putText(frame, f"MAR: {mar:.2f}", (10, 90),
				cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
	cv2.imshow("Frame", frame)
	key = cv2.waitKey(1) & 0xFF
	if key == ord("q"):
		break
cv2.destroyAllWindows()
cap.release() 
