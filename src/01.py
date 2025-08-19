import numpy as np
import matplotlib.pyplot as plt
import pylab

import numpy as np
import cv2

cap = cv2.VideoCapture('C:\\Users\\lenovo\\Desktop\\1\\遮挡2.mp4')

while(cap.isOpened()):
    ret, frame = cap.read()
    cv2.imshow('image', frame)
    k = cv2.waitKey(200)
    #q键退出
    if (k & 0xff == ord('q')):
        break

cap.release()
cv2.destroyAllWindows()
