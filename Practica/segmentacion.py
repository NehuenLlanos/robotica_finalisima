
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import time

def process_scenario_1(image):
    # frame = cv2.imread(image_path)  # or from video
    frame = image
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # linea azul
    lower_blue = np.array([100, 150, 50])
    upper_blue = np.array([140, 255, 255])
    #lower_blue = np.array([90, 50, 50])    # includes faded or shadowed blue
    #upper_blue = np.array([140, 255, 255]) # keeps strong saturated blue

    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    #  marca y flecha (rojo)
    #lower_red1 = np.array([0, 100, 100])
    #upper_red1 = np.array([10, 255, 255])
    #lower_red2 = np.array([160, 100, 100])
    #upper_red2 = np.array([180, 255, 255])
    
    lower_red1 = np.array([0, 50, 50])     # darker reds
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([160, 50, 50])   # lighter reds
    upper_red2 = np.array([180, 255, 255])

    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    
    # === FLOOR / GROUND (adjust range as needed) ===
    #lower_floor = np.array([35, 10, 160])
    #upper_floor = np.array([95, 90, 255])

    #floor_mask = cv2.inRange(hsv, lower_floor, upper_floor)
    line_or_mark = cv2.bitwise_or(blue_mask, red_mask)
    floor_mask = cv2.bitwise_not(line_or_mark)


    # === Create Output Image ===
    output = np.zeros_like(frame)
    output[floor_mask > 0] = [0, 255, 0]    # Green for floor
    output[blue_mask > 0] = [255, 0, 0]   # Blue
    output[red_mask > 0] = [0, 0, 255]    # Red

    # Muestra resulta
    # cv2.imshow("Original", frame)
    # cv2.imshow("Segmented", output)
    # cv2.waitKey(0)
    
    # cv2.destroyAllWindows()
    
    return output


def process_video(video_path, output_path="segmented_output.avi"):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    start_time = time.time()

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    # Get video dimensions and setup output video writer
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1


        segmented_frame = process_scenario_1(frame) 

        # Show and write output
        cv2.imshow("Segmented", segmented_frame)
        out.write(segmented_frame)
        

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    elapsed = time.time() - start_time
    avg_time = elapsed / frame_count
    print(f"Average time per frame: {avg_time:.4f} seconds")
    print(f"Video saved to: {output_path}")
    
import cv2
import numpy as np
import matplotlib.pyplot as plt

def analyze_video_hsv_distribution(video_path, max_frames=None):
    """
    Analyze HSV color distribution across a whole video.
    :param video_path: Path to the input video.
    :param max_frames: Optional limit on number of frames to process.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    h_values = []
    s_values = []
    v_values = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        h_values.extend(h.ravel())
        s_values.extend(s.ravel())
        v_values.extend(v.ravel())

        frame_count += 1
        if max_frames and frame_count >= max_frames:
            break

    cap.release()

    # Plot the histograms
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.hist(h_values, bins=180, color='blue')
    plt.title('Hue')
    plt.xlabel('Hue Value')
    plt.ylabel('Frequency')

    plt.subplot(1, 3, 2)
    plt.hist(s_values, bins=256, color='green')
    plt.title('Saturation')
    plt.xlabel('Saturation Value')

    plt.subplot(1, 3, 3)
    plt.hist(v_values, bins=256, color='gray')
    plt.title('Value')
    plt.xlabel('Brightness Value')

    plt.tight_layout()
    plt.show()

def main():
    path = r'Videos\video2017-3-A.avi'
    #process_video(path)
    analyze_video_hsv_distribution(path, max_frames=200)

        
    
if __name__ == "__main__":
    
    main()
    