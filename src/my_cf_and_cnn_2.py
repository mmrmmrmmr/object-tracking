import numpy as np
import cv2
from matplotlib import pyplot as plt

import vgg

def fftd(img, backwards=False):
    return cv2.dft(np.float32(img), flags=(
        (cv2.DFT_INVERSE | cv2.DFT_SCALE) if backwards else cv2.DFT_COMPLEX_OUTPUT))  # 'flags =' is necessary!


def real(img):
    return img[:, :, 0]


def imag(img):
    return img[:, :, 1]


def complexMultiplication(a, b):
    res = np.zeros(a.shape, a.dtype)
    res[:, :, 0] = a[:, :, 0] * b[:, :, 0] - a[:, :, 1] * b[:, :, 1]
    res[:, :, 1] = a[:, :, 0] * b[:, :, 1] + a[:, :, 1] * b[:, :, 0]
    return res


def complexDivision(a, b):
    # print(b.shape)
    res = np.zeros(a.shape, a.dtype)
    divisor = 1. / (b[:, :, 0] ** 2 + b[:, :, 1] ** 2)
    print(np.max(divisor), np.min(divisor))
    res[:, :, 0] = (a[:, :, 0] * b[:, :, 0] + a[:, :, 1] * b[:, :, 1]) * divisor
    res[:, :, 1] = (a[:, :, 1] * b[:, :, 0] + a[:, :, 0] * b[:, :, 1]) * divisor

    # print(np.max(a[:,:,0]), np.min(a[:,:,0]))
    # print(np.max(a[:,:,1]), np.min(a[:,:,1]))
    # print(np.max(b[:,:,0]), np.min(b[:,:,0]))
    # print(np.max(b[:,:,1]), np.min(b[:,:,1]))
    # k = b[:,:,1] / b[:,:,0]
    # ans =
    # res[:,:,0] = (1 / (1 + k*k)) * (1 / b[:,:,0]) * (a[:,:,0] + a[:,:,1]*k)
    # res[:,:,1] = (1 / (1 + k*k)) * (1 / b[:,:,0]) * (a[:,:,1] - a[:,:,0]*k)
    # print(np.max(res[:,:,0]), np.min(res[:,:,0]))
    # print(np.max(res[:,:,1]), np.min(res[:,:,1]))
    # print(np.max(ans), np.min(ans), np.mean(ans))
    print("0")
    return res


def rearrange(img):
    return np.fft.fftshift(img, axes=(0, 1))


def x2(rect):
    return rect[0] + rect[2]


def y2(rect):
    return rect[1] + rect[3]


# def limit(rect, limit):
#     if (rect[0] + rect[2] > limit[0] + limit[2]):
#         rect[2] = limit[0] + limit[2] - rect[0]
#     if (rect[1] + rect[3] > limit[1] + limit[3]):
#         rect[3] = limit[1] + limit[3] - rect[1]
#     if (rect[0] < limit[0]):
#         rect[2] -= (limit[0] - rect[0])
#         rect[0] = limit[0]
#     if (rect[1] < limit[1]):
#         rect[3] -= (limit[1] - rect[1])
#         rect[1] = limit[1]
#     if (rect[2] < 0):
#         rect[2] = 0
#     if (rect[3] < 0):
#         rect[3] = 0
#     return rect


def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

class tracker:
    def __init__(self, hog=False, fixed_window=True, multiscale=False):
        self.lambdar = 0.0001  # regularization
        self.padding = 1.5  # extra area surrounding the target
        self.output_sigma_factor = 0.125  # bandwidth of gaussian target
        self.point = None
        self.frame = None
        self.sigma = 0.2
        self.features_n = None
        self.features_o = None
        self.point_p = None
        self.gauss_c = None
        self.alp = None
        self.g_ri = None
        self.learn_r = 0.02
        self.roi_n = None
        self.roi_o = None

    def init(self, point, frame):
        self.point = list(point)
        self.point_p = self.point.copy()
        self.frame = frame
        # print(self.point)
        self.point_p[2] = cv2.getOptimalDFTSize(int(self.point[2]*self.padding))
        self.point_p[3] = cv2.getOptimalDFTSize(int(self.point[3]*self.padding))
        self.point_p[0] = self.point[0]-int((self.point_p[2]-self.point[2])/2)
        self.point_p[1] = self.point[1]-int((self.point_p[3]-self.point[3])/2)
        # print(self.point)
        # print(self.point_p)

        self.getroi()
        self.roi_o = self.roi_n
        self.features_o = self.features_n
        self.gauss_c = self.gaussianCorrelation(self.features_n, self.features_n)
        # self.g_ri = fftd(self.createGaussianPeak(self.point_p[3], self.point_p[2]))
        self.g_ri = fftd(self.createGaussianPeak(self.gauss_c.shape[0], self.gauss_c.shape[1]))
        self.alp = self.train()

    def detect(self, frame):# 跟踪并调整本帧位置
        self.frame = frame
        self.getroi()
        self.gauss_c = self.gaussianCorrelation(self.features_o, self.features_n)
        ans = complexMultiplication(self.alp, self.gauss_c)
        res = fftd(ans, True)[:,:,0]
        cv2.imshow('ans', normalization(res))
        (y, x) = np.unravel_index(res.argmax(), res.shape)
        x = int(ans.shape[1]/2) - x
        y = int(ans.shape[0]/2) - y
        # print(x,y)
        self.point_p[0] = self.point_p[0] + int(x*(self.point_p[2])/(ans.shape[1]))
        self.point_p[1] = self.point_p[1] + int(y*(self.point_p[3])/(ans.shape[0]))
        # self.limit()
        self.point[0] = self.point[0] + int(x*(self.point_p[2])/(ans.shape[1]))
        self.point[1] = self.point[1] + int(y*(self.point_p[3])/(ans.shape[0]))
        # self.point[0] = self.point_p[0] + int((self.point_p[2] - self.point[2]) / 2)
        # self.point[1] = self.point_p[1] + int((self.point_p[3] - self.point[3]) / 2)
        ###################################
        # 尺度加在这里
        self.update()

    # def limit(self):
    #     if self.point_p[0] > self.frame.shape[0] - self.point_p[2]:
    #         self.point_p[0] = self.frame.shape[0] - self.point_p[2]
    #     if self.point_p[1] > self.frame.shape[1] - self.point_p[3]:
    #         self.point_p[1] = self.frame.shape[1] - self.point_p[3]

    def update(self):# 更新模型参数
        # self.roi_o = self.roi_n
        self.getroi()
        self.features_o = self.learn_new(self.features_o, self.features_n)
        self.gauss_c = self.gaussianCorrelation(self.features_o, self.features_n)
        alp = self.train()
        # self.alp[:, :, 0] = self.learn_new(self.alp[:, :, 0], alp[:, :, 0])
        # self.alp[:, :, 1] = self.learn_new(self.alp[:, :, 1], alp[:, :, 1])
        self.alp = self.learn_new(self.alp, alp)
        self.roi_o = self.learn_new(self.roi_o, self.roi_n)

    def learn_new(self, o, n):
        return n*self.learn_r+o*(1-self.learn_r)

    def train(self):
        return complexDivision(self.g_ri, self.gauss_c)

    def getroi(self):
        frame = self.frame.copy()
        self.roi_n = self.getroi3(self.point_p)
        self.roi_n = cv2.resize(self.roi_n, [vgg.TARGET_IMG_SIZE, vgg.TARGET_IMG_SIZE])
        self.roi_n = self.roi_n * vgg.hann
        cv2.imshow('3',self.roi_n.astype(np.uint8))
        self.features_n = self.get_features(self.roi_n)

    def getroi3(self, p):
        frame = self.frame.copy()
        return frame[p[1]:p[1]+p[3], p[0]:p[0]+p[2], :]

    def get_features(self, frame):
        x = vgg.extract_feature(vgg.model, frame)

        return x


    def gaussianCorrelation(self, x1, x2):
        c = np.zeros((x1.shape[1], x1.shape[2]), np.float32)
        for i in range(x1.shape[0]):
            x1aux = x1[i]
            x2aux = x2[i]
            caux = cv2.mulSpectrums(fftd(x1aux), fftd(x2aux), 0, conjB=True)
            caux = real(fftd(caux, True))
                # caux = rearrange(caux)
            c += caux

        d = (np.sum(x1* x1) + np.sum(x2 * x2) - 2.0 * c) / (
                        x1.shape[0] * x1.shape[1] * x1.shape[2])

        d = d * (d >= 0)
        d = np.exp(-d / (self.sigma * self.sigma))
        # cv2.imshow("d", normalization(d))
        return fftd(normalization(d))

    def createGaussianPeak(self, sizey, sizex):
        syh, sxh = sizey / 2, sizex / 2
        output_sigma = np.sqrt(sizex * sizey) / self.padding * self.output_sigma_factor
        mult = -0.5 / (output_sigma * output_sigma)
        y, x = np.ogrid[0:sizey, 0:sizex]
        y, x = (y - syh) ** 2, (x - sxh) ** 2
        res = np.exp(mult * (y + x))
        return res


# if __name__ == '__main__':
#     t = tracker()
#     img = cv2.imread('/media/mmr/Samsung_T5/01.png')
#     cv2.imshow('1', img)
#     # cv2.waitKey(1)
#     img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     x = 10
#     y = 10
#     w = 100
#     h = 100
#     img_1 = img_gray[y:y+h, x:x+w]
#     cv2.imshow('2', img_1)
#     img_11 = img_1.astype(np.float32) / 255.0
#     c_1 = t.gaussianCorrelation(img_11, img_11)
#     cv2.imshow('c_1', c_1)
#     x = x+30
#     img_2 = img_gray[y:y+h, x:x+w]
#     cv2.imshow('22', img_2)
#     img_22 = img_2.astype(np.float32) / 255.0
#     c_2 = t.gaussianCorrelation(img_11, img_22)
#     cv2.imshow('c_2', c_2)
#
#     g = t.createGaussianPeak(h, w)
#     g_ri = fftd(g)
#     alp = complexDivision(g_ri, fftd(c_1))
#     ans_1 = complexMultiplication(alp, fftd(c_1))
#     ans_2 = complexMultiplication(alp, fftd(c_2))
#     plt.figure(1)
#     plt.imshow(normalization(fftd(ans_1, True)[:, :, 0]))
#     plt.figure(2)
#     plt.imshow(normalization(fftd(ans_2, True)[:, :, 0]))
#     plt.figure(3)
#     plt.imshow(normalization(fftd(g_ri, True)[:, :, 0]))
#     plt.figure(4)
#     plt.imshow(normalization(cv2.idft(g_ri)[:, :, 0]))
#     cv2.waitKey(1000)




