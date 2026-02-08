import cv2
import numpy as np
red = (0, 0, 255)
green = (0, 255, 0)

def calculate_angle(a, b, c):# Function to calculate angle between three points
    a = np.array(a)  #Point A
    b = np.array(b)  #Point B middle poin
    c = np.array(c)  #Point C

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


cap = cv2.VideoCapture(0)# Initialize video capture
roi_top = 100
roi_bottom = 650
roi_left = 250
roi_right = 500

# Variables for counting repetitions
count = 0
stage = None
previous_angle = 0

# Threshold for angle changes to count a rep
angle_threshold = 10

while True:
    ret, frame = cap.read()
    if not ret:
        break
    roi = frame[roi_top:roi_bottom, roi_left:roi_right]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours,heirarchies = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours)>0:# Find the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        a = 0.02*cv2.arcLength(largest_contour, True)#Approximate the contour with fewer points
        approx = cv2.approxPolyDP(largest_contour,a, True)

        if len(approx) >= 3:
            shoulder = approx[0][0]
            elbow = approx[len(approx) // 2][0]
            wrist = approx[-1][0]

            angle = calculate_angle(shoulder, elbow, wrist)

            # Display angle
            cv2.putText(roi, f'Angle: {int(angle)}', 
                        tuple(elbow), cv2.FONT_HERSHEY_COMPLEX, 0.5, red, 2, cv2.LINE_AA)

            # formula to calculate curl count
            if angle >100:
                stage = "down"
            if angle < 30 and stage == "down" and abs(previous_angle - angle) > angle_threshold:
                stage = "up"
                count += 1

            

            # Display count
            cv2.putText(roi, f'Reps: {count}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, green, 2, cv2.LINE_AA)

        # Draw the approximated contour
        cv2.drawContours(roi, [approx], 0, green, 3)

    # Display the ROI
    cv2.imshow('ROI', roi)

    # Display the original frame with ROI highlighted
    cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (0, 255, 0), 2)
    cv2.imshow('Bicep Curl Detector', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()