
import cv2
import numpy as np  
import os  
import matplotlib.pyplot as plt 
from segmentacion import process_video, process_scenario_1


def mark_entry_exit(input_path):

    exits = {}
    path_contour = None
    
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
            path_contour = largest  # store for return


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

            exits = {
                'entry': bottom_center,
                'top': top_exit,
                'left': left_exit,
                'right': right_exit
            }
        
        out.write(frame)

        # Optional: Show live
        #cv2.imshow('Marked Frame', frame)
        #print(classify_scene(path_contour,exits))
        
        #if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    return path_contour, exits



def classify_scene(contour, exits):
    """Tool to classify scene (right- or left curve and intersection)
    Clasificación de las escenas: línea recta, curva derecha/izquierda, cruce con dos o tres salidas.


    Args:
        contour (_type_): _description_
        exits (_type_): _description_

    Returns:
        string: String with scene classification
    """
    # Fit a line to the contour points
    [vx, vy, x0, y0] = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01)
    angle_rad = np.arctan2(vy, vx)
    angle_deg = np.degrees(angle_rad)

    # Count only top/left/right exits, ignore 'entry'
    exit_count = sum(1 for k in ['top', 'left', 'right'] if exits.get(k) is not None)
    # Intersection
    if exit_count >= 2:
        return f"Intersection with {exit_count} exits"
    # Straight / Curve
    if abs(angle_deg) < 10:
        return "Straight line"
    elif angle_deg < 10:
        return "Right curve"
    elif angle_deg > -10:
        return "Left curve"
    return "Unknown"

def process_single_frame(frame):
    
    """
    Processes each frame and finds entry, exit and error


    Returns:
        _type_: frame, path_contour, exits, error 
    """
    path_contour = None
    exits = {}
    error = None
    lower_blue = np.array([100, 150, 50])
    upper_blue = np.array([140, 255, 255])
    segmented_frame = process_scenario_1(frame)
    hsv = cv2.cvtColor(segmented_frame, cv2.COLOR_BGR2HSV)
    #Segmentacion
    
    
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
            largest = max(contours, key=cv2.contourArea)
            path_contour = largest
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

            exits = {
                'entry': bottom_center,
                'top': top_exit,
                'left': left_exit,
                'right': right_exit
            }
            
            error = estimate_line_error(segmented_frame)
            
        
        
    return frame, path_contour, exits, error

def mark_entry_exit_vol2(input_path):
    """Algoritmo de reconocimiento de la escena y los puntos de entrada y salidas de la misma. Both scene classification and entry/exits
    

    Args:
        input_path (string): path tp video to be processed

    Returns:
        _type_: _description_
    """

    exits = {}
    path_contour = None
    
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
        new_frame, path_contour, exits, error = process_single_frame(frame)
        scene_type = classify_scene(path_contour, exits)
        cv2.putText(new_frame, f"Scene: {scene_type}", (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        new_frame= mark_best_exit(new_frame,exits,show = False)
        #print(classify_scene(path_contour,exits))
        cv2.putText(new_frame, f"Error: {error}", (30, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


        out.write(new_frame)
        

        # Optional: Show live
        # cv2.imshow('Marked Frame', new_frame)
        #if cv2.waitKey(1) & 0xFF == ord('q'):
        #    break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    return path_contour, exits, error
    
def get_arrow_contour(frame):
    """Find arrow, return None if no arrow contour

    Args:
        frame (_type_): _description_

    Returns:
        _type_: _description_
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_arrow = cv2.bitwise_or(mask1, mask2)

    contours, _ = cv2.findContours(mask_arrow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None

def get_arrow_vector(arrow_contour):
    """Get arrow vector

    Args:
        arrow_contour (_type_): _description_

    Returns:
        _type_: _description_
    """
    if len(arrow_contour) < 5:
        return None

    ellipse = cv2.fitEllipse(arrow_contour)
    angle = ellipse[2]  # in degrees
    angle_rad = np.radians(angle)
    # Arrow direction as unit vector
    dx = np.cos(angle_rad)
    dy = np.sin(angle_rad)
    return np.array([dx, dy]), ellipse


def choose_best_exit(entry, exits, arrow_vector):
    """Find best exit

    Args:
        entry (_type_): _description_
        exits (_type_): _description_
        arrow_vector (_type_): _description_

    Returns:
        _type_: _description_
    """
    best_exit = None
    best_dot = -1  # Highest cosine similarity

    for label, pt in exits.items():
        if label == 'entry' or pt is None:
            continue

        # Vector from entry to exit
        vec = np.array([pt[0] - entry[0], pt[1] - entry[1]])
        vec = vec / (np.linalg.norm(vec) + 1e-6)  # normalize

        dot = np.dot(arrow_vector, vec)  # cosine similarity
        if dot > best_dot:
            best_dot = dot
            best_exit = label

    return best_exit



def mark_best_exit(frame, exits, show = True):
    """ Algoritmo de análisis de la orientación de la flecha y determinación de la salida elegida. 
    Draw best exit on frame
    

    Args:
        frame (_type_): _description_
        exits (_type_): _description_
        show (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """
    output = frame.copy()
    h, w = frame.shape[:2]

    entry_point = exits.get('entry', None)
    if entry_point is None:
        return output
    
    arrow_contour = get_arrow_contour(output)
    
    if arrow_contour is None:
        return output
    
    result = get_arrow_vector(arrow_contour)
    if result is None:
        return output

    arrow_vec, ellipse = result
    
    # Choose best matching exit based on dot product
    best_exit = None
    best_exit = choose_best_exit(entry_point,exits,arrow_vec)

    # Mark entry point
    cv2.circle(output, entry_point, 6, (255, 255, 255), -1)

    best_exit_point = exits.get(best_exit)
    if best_exit_point and best_exit:
        cv2.putText(output, f"exit_preferred", (best_exit_point[0] +10, best_exit_point[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.arrowedLine(output, entry_point, best_exit_point, (0, 255, 255), 3)
        
    
    if show:
        cv2.imshow('Marked Exit', output)
        cv2.waitKey(0) 
    cv2.destroyAllWindows()

    return output


def estimate_line_error(frame):
    """Estimate line error. Estima el error de seguimiento de la línea.
"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([100, 150, 50])
    upper_blue = np.array([140, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    moments = cv2.moments(mask)
    
    if moments["m00"] > 0:
        cx = int(moments["m10"] / moments["m00"])  # centroid x
        center_x = frame.shape[1] // 2
        error = center_x - cx
        return error
    else:
        return None  # line not detected

    
def main():
    # First mark entry exit
    input_path = r'Videos\video2017-3-A.avi'
    #input_path = r'Videos\proyectoRobotica-1920-line1-video-2020-04-20 (1).avi'
    #mark_entry_exit_vol2(input_path)
    
    
    #Classify Scene (Straight / Curve / Intersection)
    # frame,contour,exits = process_single_frame(frame)
    # print(classify_scene(contour,exits))
    
    
    #Classify Scene (Straight / Curve / Intersection)
    #frame,contour,exits = process_single_frame(frame)
    #print(classify_scene(contour,exits))
    # mark_best_exit(frame,exits)
    mark_entry_exit_vol2(input_path)
    

    
   

if __name__ == "__main__":
    
    
    main()
    