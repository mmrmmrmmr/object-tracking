import numpy as np
import cv2
from time import time
from matplotlib import pyplot as plt

# import my_cf_and_cnn_1
import my_cf_and_cnn
# import my_cf_and_cnn_3



def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

def OnMouseAction(event, x, y, flags, param):
    global img, position1, position2
    if event == cv2.EVENT_LBUTTONDOWN:  # 按下左键
        position1 = [x, y]
        position2 = None

    elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:  # 按住左键拖曳不放开
        position2 = [x, y]

    elif event == cv2.EVENT_LBUTTONUP:  # 放开左键
        position2 = [x, y]
    # print(position1, position2)


if __name__ == '__main__':

    # 初始化视频捕获设备
    gVideoDevice = cv2.VideoCapture(0)
    v = cv2.VideoWriter('C:\\Users\\lenovo\\Desktop\\中期\\fake\\11.mp4', 0x7634706d, 25, (1280, 720))
    cv2.namedWindow('selection', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('selection', OnMouseAction)
    position1 = None
    position2 = None

    # my_tracker = my_cf_and_cnn_1.tracker(False, True, True)
    my_tracker = my_cf_and_cnn.tracker(False, True, True)
    # my_tracker = my_cf_and_cnn_3.tracker(False, True, True)
    cap = cv2.VideoCapture('C:\\Users\\lenovo\\Desktop\\1651458729071.mp4')
    frame = None
    frame_s = None
    while True:

        CapStatus, frame = cap.read()
        frame_s = frame.copy()
        v.write(frame)
        cv2.imshow('selection', frame_s)
        k = cv2.waitKey(100)

        if (k & 0xff == ord('q')):
            # v.release()
            break

    while True:
        f = frame_s.copy()


        if CapStatus == False:
            continue
        if position1 != None and position2!= None:
            cv2.rectangle(f, position1, position2, (0, 0, 255), 2, 4)
        cv2.imshow('selection', f)

        if cv2.waitKey(1) & 0xFF == ord('q'):

            my_tracker.init(np.array([
                                    min(position1[0], position2[0]), min(position1[1], position2[1]), abs(position1[0] - position2[0]), abs(position1[1] - position2[1])
                                      ]),
                            frame)
            break
    duration = 0.01

    while True:
        CapStatus, frame = cap.read()
        if CapStatus == False:
            v.release()
            break
        t0 = time()
        my_tracker.detect(frame)
        print(my_tracker.point)
        cv2.rectangle(frame, (my_tracker.point[0], my_tracker.point[1]), (my_tracker.point[0]+my_tracker.point[2], my_tracker.point[1]+my_tracker.point[3]),
                      (0, 255, 0), 3)
        # cv2.rectangle(frame, (my_tracker.point_p[0], my_tracker.point_p[1]), (my_tracker.point_p[0]+my_tracker.point_p[2], my_tracker.point_p[1]+my_tracker.point_p[3]),
        #               (0, 255, 255), 1)
        t1 = time()
        duration = 0.8 * duration + 0.2 * (t1 - t0)
        # duration = t1-t0
        # cv2.putText(frame, 'FPS: ' + str(1 / duration)[:4].strip('.'), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        #             (0, 0, 255), 2)
        cv2.imshow('selection', frame)
        v.write(frame)
        cv2.waitKey(1)
    v.release()