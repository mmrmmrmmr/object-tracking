import os

name_list = list()
num = 0
path = "J:\\Dataset-UAV-123\\data\\UAV123\\data_seq\\UAV123\\10"

for filename in os.listdir(path):
    name_list.append(path + '/' + filename)
    num += 1


import numpy as np
import cv2
from time import time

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

img = cv2.imread(name_list[0]).shape
size = (img[1], img[0])
v = cv2.VideoWriter('./CameraIrRaw.mp4',-1,25,size)

t = 0

if __name__ == '__main__':

    # 初始化视频捕获设备
    # gVideoDevice = cv2.VideoCapture(0)

    cv2.namedWindow('selection', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('selection', OnMouseAction)
    position1 = None
    position2 = None

    # my_tracker = my_cf_and_cnn_1.tracker(False, True, True)
    my_tracker_1 = my_cf_and_cnn.tracker(False, True, False)
    my_tracker_2 = my_cf_and_cnn.tracker(False, True, False)
    my_tracker_3 = my_cf_and_cnn.tracker(False, True, False)
    # my_tracker = my_cf_and_cnn_3.tracker(False, True, True)
    flag = 1
    i = 320
    while True:
        # CapStatus, frame = gVideoDevice.read()
        frame = cv2.imread(name_list[i])

        if cv2.waitKey(1) & 0xFF == ord('n'):
            i += 1
            continue

        frame_s = frame.copy()

        if position1 != None and position2!= None:
            cv2.rectangle(frame_s, position1, position2, (0, 0, 255), 2, 4)
        cv2.imshow('selection', frame_s)

        if cv2.waitKey(1) & 0xFF == ord('q'):

            my_tracker_1.init(np.array([
                                    min(position1[0], position2[0]), min(position1[1], position2[1]), abs(position1[0] - position2[0]), abs(position1[1] - position2[1])
                                      ]),
                            frame)
            break

    while True:
        # CapStatus, frame = gVideoDevice.read()
        frame = cv2.imread(name_list[i])

        if cv2.waitKey(1) & 0xFF == ord('n'):
            i += 1
            continue

        frame_s = frame.copy()

        if position1 != None and position2!= None:
            cv2.rectangle(frame_s, position1, position2, (0, 0, 255), 2, 4)
        cv2.imshow('selection', frame_s)

        if cv2.waitKey(1) & 0xFF == ord('q'):

            my_tracker_2.init(np.array([
                                    min(position1[0], position2[0]), min(position1[1], position2[1]), abs(position1[0] - position2[0]), abs(position1[1] - position2[1])
                                      ]),
                            frame)
            break

    duration = 0.01

    while i < num:
        # CapStatus, frame = gVideoDevice.read()
        # if CapStatus == False | frame.all() == None:
        #     continue
        frame = cv2.imread(name_list[i])
        t0 = time()
        if i == 330:
            while flag:
                frame = cv2.imread(name_list[i])

                if cv2.waitKey(1) & 0xFF == ord('n'):
                    i += 1
                    continue

                frame_s = frame.copy()

                if position1 != None and position2 != None:
                    cv2.rectangle(frame_s, position1, position2, (0, 0, 255), 2, 4)
                cv2.imshow('selection', frame_s)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    my_tracker_3.init(np.array([
                        min(position1[0], position2[0]), min(position1[1], position2[1]),
                        abs(position1[0] - position2[0]), abs(position1[1] - position2[1])
                    ]),
                        frame)
                    flag = 0
                    break

        my_tracker_1.detect(frame)
        my_tracker_2.detect(frame)
        if flag == 0:
            my_tracker_3.detect(frame)
            cv2.rectangle(frame, (my_tracker_3.point[0], my_tracker_3.point[1]),
                          (my_tracker_3.point[0] + my_tracker_3.point[2], my_tracker_3.point[1] + my_tracker_3.point[3]),
                          (0, 255, 255), 1)
        # print(my_tracker.point)
        cv2.rectangle(frame, (my_tracker_1.point[0], my_tracker_1.point[1]), (my_tracker_1.point[0]+my_tracker_1.point[2], my_tracker_1.point[1]+my_tracker_1.point[3]),
                      (0, 255, 255), 1)
        # cv2.rectangle(frame, (my_tracker.point_p[0], my_tracker.point_p[1]), (my_tracker.point_p[0]+my_tracker.point_p[2], my_tracker.point_p[1]+my_tracker.point_p[3]),
        #               (0, 255, 255), 1)
        cv2.rectangle(frame, (my_tracker_2.point[0], my_tracker_2.point[1]),
                      (my_tracker_2.point[0] + my_tracker_2.point[2], my_tracker_2.point[1] + my_tracker_2.point[3]),
                      (0, 255, 255), 1)

        t1 = time()
        duration = 0.8 * duration + 0.07 * (t1 - t0)
        # duration = t1-t0
        cv2.putText(frame, 'FPS: ' + str(1 / duration)[:4].strip('.'), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 4)
        cv2.imshow('2', frame)
        v.write(frame)
        i += 1
        cv2.waitKey(1)

        if cv2.waitKey(10) & 0xFF == ord('k'):
            v.release()
            t = 1
            print("end")
            break
    if t == 0:
        v.release()
    print("end")

