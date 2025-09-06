import cv2


face_detect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml") # Pretrained face detection model
cam = cv2.VideoCapture(0) # opens web cam

while True:
    box,image = cam.read() 
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # grayscales the image
    rect = face_detect.detectMultiScale(grayscale,1.3,6) #returns a list of rectangles where a face is detected


    for(x1,y1,w1,h1) in rect:
        cv2.rectangle(image, (x1,y1), (x1+w1,y1+h1), (255,20,25), 10)

    cv2.imshow('Face Detector', image)
    exit = cv2.waitKey(20) & 0xff
    if exit == 27:  #stops when esc is pressed
        break

cam.release()
cv2.destroyAllWindows()


