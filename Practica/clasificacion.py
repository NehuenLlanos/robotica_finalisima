import cv2
import glob
import numpy as np
from sklearn.neighbors import KNeighborsClassifier,NearestCentroid 
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def statistics(X_train,y_train):
    """Show Confusion matrix and training accuraacy

    Args:
        X_train (_type_): _description_
        y_train (_type_): _description_
    """
    y_pred = clf.predict(X_train)
    acc = accuracy_score(y_train, y_pred)
    print(f"Training Accuracy: {acc:.2%}")
    cm = confusion_matrix(y_train, y_pred, labels=clf.classes_)
    ConfusionMatrixDisplay(cm, display_labels=clf.classes_).plot()
    plt.title("ConfusionMatrix")
    plt.show()
    




    

def extract_red_masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    return cv2.bitwise_or(mask1, mask2)

def extract_hu_descriptor(mask):
    if cv2.countNonZero(mask) == 0:
        return np.zeros(7)
    moments = cv2.moments(mask)
    hu = cv2.HuMoments(moments).flatten()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)




def classify_signs_in_video(video_path, clf, output_path="classified_output.avi"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Could not open video.")
        return

    width, height = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        red_mask = extract_red_masks(frame)
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 20 or h < 20 or cv2.contourArea(cnt) < 300:
                continue



            roi = frame[y:y+h, x:x+w]
            mask = extract_red_masks(roi)
            descriptor = extract_hu_descriptor(mask)
            

            try:
                label = clf.predict([descriptor])[0]
                color = (0, 255, 0)
            except:
                label = "?"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out.write(frame)
        cv2.imshow("Classified Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Output saved to: {output_path}")


## Training
X_train, y_train = [], []
for class_name in ["man", "stairs","telephone", "woman"]:
    for path in glob.glob(f"marcas/{class_name}/*.png"):
        img = cv2.imread(path)
        mask = extract_red_masks(img)
        mask = cv2.resize(mask, (64, 64))
        descriptor = extract_hu_descriptor(mask)
        X_train.append(descriptor)
        y_train.append(class_name)

#clf = NearestCentroid() # This or KNeighborsClassifier and compare stats

clf = KNeighborsClassifier() 

clf.fit(X_train, y_train)

path = r'C:\Users\Ulrikke Bjune Hopen\Pictures\Robotica\Robotica_final\test.avi'
classify_signs_in_video(path,clf,r'Videos\trained.avi')


statistics(X_train,y_train)