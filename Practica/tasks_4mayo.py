
import cv2
import numpy as np  
import os  
import matplotlib.pyplot as plt 

def mark_entry_exit(input_path):


    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter('marked_entries_exits.avi', cv2.VideoWriter_fourcc(*'XVID'),fps, (frame_width, frame_height))
    # Define HSV range for blue (adjust if needed based on video)
    lower_blue = np.array([100, 150, 50])
    upper_blue = np.array([140, 255, 255])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)

            # Draw path outline for visual aid
            # cv2.drawContours(frame, [largest], -1, (255, 255, 255), 2)

            # Get extreme points
            top = tuple(largest[largest[:, :, 1].argmin()][0])
            bottom = tuple(largest[largest[:, :, 1].argmax()][0])
            left = tuple(largest[largest[:, :, 0].argmin()][0])
            right = tuple(largest[largest[:, :, 0].argmax()][0])
            # Find all points at the bottom-most Y level
            
            # Find all points at the bottom-most Y level
            bottom_y = largest[:, :, 1].max()
            bottom_points = largest[largest[:, :, 1] == bottom_y][:, 0]  # Get (x, y) coordinates

            if bottom_points.ndim == 0:
                avg_bottom_x = int(bottom_points)
            else:
                avg_bottom_x = int(np.mean(bottom_points))
            bottom_center = (avg_bottom_x, bottom_y)
            # Define vertical margin to skip exits near the bottom
            exit_margin = 20  # pixels

            h, w = frame.shape[:2]
            border_threshold = 5  # pixels from edge

            # Create flags for exits
            top_exit = None
            left_exit = None
            right_exit = None

            for pt in largest[:, 0]:  # shape (N, 2)
                x, y = pt
                if y <= border_threshold:
                    top_exit = (x, y)
                elif x <= border_threshold:
                    left_exit = (x, y)
                elif x >= w - border_threshold:
                    right_exit = (x, y)




            # Draw markers
            cv2.circle(frame, bottom_center, 6, (0, 255, 255), -1)  # Entry (Yellow)
            if top_exit:
                cv2.circle(frame, top_exit, 6, (0, 0, 255), -1) #Top (Red)
            if left_exit:
                cv2.circle(frame, left_exit, 6, (255, 0, 255), -1) #Left (Purple)
            if right_exit:
                cv2.circle(frame, right_exit, 6, (0, 255, 0), -1) # Right (Green)


        out.write(frame)

        # Optional: Show live
        # cv2.imshow('Marked Frame', frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #    break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


input_path = r'practica_21abril\segmented_output.avi'
mark_entry_exit(input_path)