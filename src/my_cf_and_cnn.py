import numpy as np
import cv2
from matplotlib import pyplot as plt

import vgg
import fhog


def complexDivisionReal(a, b):
    res = np.zeros(a.shape, a.dtype)
    divisor = 1. / b

    res[:, :, 0] = a[:, :, 0] * divisor
    res[:, :, 1] = a[:, :, 1] * divisor
    return res


def cutOutsize(num, limit):
    if num < 0: num = 0
    elif num > limit - 1: num = limit - 1
    return int(num)

def extractImage(img, cx, cy, patch_width, patch_height):
    xs_s = np.floor(cx) - np.floor(patch_width / 2)
    xs_s = cutOutsize(xs_s, img.shape[1])

    xs_e = np.floor(cx + patch_width - 1) - np.floor(patch_width / 2)
    xs_e = cutOutsize(xs_e, img.shape[1])

    ys_s = np.floor(cy) - np.floor(patch_height / 2)
    ys_s = cutOutsize(ys_s, img.shape[0])

    ys_e = np.floor(cy + patch_height - 1) - np.floor(patch_height / 2)
    ys_e = cutOutsize(ys_e, img.shape[0])

    return img[ys_s:ys_e, xs_s:xs_e]


# def fftd(img, backwards=False, byRow=False):
#     return cv2.dft(np.float32(img), flags=(
#         (cv2.DFT_INVERSE | cv2.DFT_SCALE) if backwards else cv2.DFT_COMPLEX_OUTPUT))  # 'flags =' is necessary!


def fftd(img, backwards=False, byRow=False):

    if byRow:
        return cv2.dft(np.float32(img), flags=(cv2.DFT_ROWS | cv2.DFT_COMPLEX_OUTPUT))
    else:
        return cv2.dft(np.float32(img), flags=((cv2.DFT_INVERSE | cv2.DFT_SCALE) if backwards else cv2.DFT_COMPLEX_OUTPUT))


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
    return res


def rearrange(img):
    return np.fft.fftshift(img, axes=(0, 1))


def x2(rect):
    return rect[0] + rect[2]


def y2(rect):
    return rect[1] + rect[3]



def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

class tracker:
    def __init__(self, hog=False, fixed_window=True, multi_scale=False):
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
        self.learn_r = 0.01
        self.roi_n = None
        self.roi_o = None
        self._multiscale = multi_scale
        if multi_scale:
            self.template_size = 50 # 模板大小，在计算_tmpl_sz时，较大边长被归一成96，而较小边长按比例缩小
            self.scale_padding = 1.0
            self.scale_step = 1.05 # default: 1.02，多尺度估计的时候的尺度步长
            self.scale_sigma_factor = 0.25
            self.n_scales = 33 # default: 33，尺度估计器样本数
            self.scale_lr = 0.025
            self.scale_max_area = 512
            self.scale_lambda = 0.01
        elif fixed_window:
            self.template_size = 96
            self.scale_step = 1
        else:
            self.template_size = 1
            self.scale_step = 1
        self._hogfeatures = True if hog or multi_scale else False
        if self._hogfeatures:  # HOG feature
            # VOT
            self.interp_factor = 0.012  # linear interpolation factor for adaptation; 自适应的线性插值因子
            self.sigma = 0.6  # gaussian kernel bandwidth; 高斯卷积核带宽
            # TPAMI   #interp_factor = 0.02   #sigma = 0.5
            self.cell_size = 4  # HOG cell size; HOG元胞数组尺寸

            print('Numba Compiler initializing, wait for a while.')

        else:  # raw gray-scale image # aka CSK tracker
            self.interp_factor = 0.075
            self.sigma = 0.2
            self.cell_size = 1
            self._hogfeatures = False

        self._tmpl_sz = [0, 0]
        self._roi = [0., 0., 0., 0.]
        self.size_patch = [0, 0, 0]
        self._scale = 1.
        self._alphaf = None  # numpy.ndarray (size_patch[0], size_patch[1], 2)
        self._prob = None  # numpy.ndarray (size_patch[0], size_patch[1], 2)
        self._tmpl = None  # numpy.ndarray raw: (size_patch[0], size_patch[1]) hog: (size_patch[2], size_patch[0]*size_patch[1])
        self.hann = None  # numpy.ndarray raw: (size_patch[0], size_patch[1]) hog: (size_patch[2], size_patch[0]*size_patch[1])

        # Scale properties
        self.currentScaleFactor = 1
        self.base_width = 0  # initial ROI widt
        self.base_height = 0  # initial ROI height
        self.scaleFactors = None  # all scale changing rate, from larger to smaller with 1 to be the middle
        self.scale_model_width = 0  # the model width for scaling
        self.scale_model_height = 0  # the model height for scaling
        self.min_scale_factor = 0.  # min scaling rate
        self.max_scale_factor = 0.  # max scaling rate

        # self._num = None
        # self._den = None

        self.sf_den = None
        self.sf_num = None

        self.s_hann = None
        self.ysf = None

        self._roi = None
        self.TARGET_IMG_SIZE_x = None
        self.TARGET_IMG_SIZE_y = None
        self.hann3 = None

    def init(self, point, frame):
        self.point = list(point)
        self.point_p = self.point.copy()
        self.frame = frame
        # print(self.point)
        self.point_p[2] = int(self.point[2]*self.padding)
        self.point_p[3] = int(self.point[3]*self.padding)
        self.point_p[0] = self.point[0]-int((self.point_p[2]-self.point[2])/2)
        self.point_p[1] = self.point[1]-int((self.point_p[3]-self.point[3])/2)
        # print(self.point)
        # print(self.point_p)
        self.TARGET_IMG_SIZE_x = cv2.getOptimalDFTSize(vgg.TARGET_IMG_SIZE)
        self.TARGET_IMG_SIZE_y = cv2.getOptimalDFTSize(int(vgg.TARGET_IMG_SIZE*self.point[3]/self.point[2]))
        self.hann3 = self.hannc()
        self.hann3 = cv2.merge([self.hann3, self.hann3, self.hann3])
        self.getroi()
        self.roi_o = self.roi_n
        self.features_o = self.features_n
        self.gauss_c = self.gaussianCorrelation(self.features_n, self.features_n)
        # self.g_ri = fftd(self.createGaussianPeak(self.point_p[3], self.point_p[2]))
        self.g_ri = fftd(self.createGaussianPeak(self.gauss_c.shape[0], self.gauss_c.shape[1]))
        self.alp = self.train()
        if self._multiscale:
            self._roi = self.point_p
            self.dsstInit(self.point_p, self.frame)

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
        ox = self.point_p[0] + int(x*(self.point_p[2])/(ans.shape[1]))
        oy = self.point_p[1] + int(y*(self.point_p[3])/(ans.shape[0]))
        self._multiscale = 0
        if ox < 1070:
            self.point_p[0] = ox
            # self._multiscale = 1
        if oy < 650:
            self.point_p[1] = oy
            self._multiscale = 0
        # self.limit()

        # self.point[0] = self.point_p[0] + int((self.point_p[2] - self.point[2]) / 2)
        # self.point[1] = self.point_p[1] + int((self.point_p[3] - self.point[3]) / 2)
        ###################################
        # 尺度加在这里

        self._roi = self.point_p
        if self._multiscale:

            # 更新尺度
            scale_pi = self.detect_scale(self.frame)
            print(scale_pi)
            # print(self._roi)
            self.currentScaleFactor = self.currentScaleFactor * self.scaleFactors[scale_pi[0]]
            if self.currentScaleFactor < self.min_scale_factor:
                self.currentScaleFactor = self.min_scale_factor
            # elif self.currentScaleFactor > self.max_scale_factor:
            #     self.currentScaleFactor = self.max_scale_factor

            self.train_scale(self.frame)

            self.point_p = list(map(int, self._roi))


        # self.point[0] = self.point[0] + int(x*(self.point_p[2])/(ans.shape[1]))
        # self.point[1] = self.point[1] + int(y*(self.point_p[3])/(ans.shape[0]))
        self.point[2] = int(self.point_p[2] / self.padding)
        self.point[3] = int(self.point_p[3] / self.padding)
        self.point[0] = int(self.point_p[0] + self.point_p[2]/2 -self.point[2]/2)
        self.point[1] = int(self.point_p[1] + self.point_p[3]/2 -self.point[3]/2)

        self.update()
    #################
    ### 尺度估计器 ###
    #################

    def computeYsf(self):
        scale_sigma2 = (self.n_scales / self.n_scales ** 0.5 * self.scale_sigma_factor) ** 2
        _, res = np.ogrid[0:0, 0:self.n_scales]
        ceilS = np.ceil(self.n_scales / 2.0)
        res = np.exp(- 0.5 * (np.power(res + 1 - ceilS, 2)) / scale_sigma2)
        return fftd(res)

    def createHanningMatsForScale(self):
        _, hann_s = np.ogrid[0:0, 0:self.n_scales]
        hann_s = 0.5 * (1 - np.cos(2 * np.pi * hann_s / (self.n_scales - 1)))
        return hann_s

    # 初始化尺度估计器
    def dsstInit(self, roi, image):
        self.base_width = roi[2]
        self.base_height = roi[3]

        # Guassian peak for scales (after fft)
        self.ysf = self.computeYsf()
        self.s_hann = self.createHanningMatsForScale()

        # Get all scale changing rate
        scaleFactors = np.arange(self.n_scales)
        ceilS = np.ceil(self.n_scales / 2.0)
        self.scaleFactors = np.power(self.scale_step, ceilS - scaleFactors - 1)

        # Get the scaling rate for compressing to the model size
        scale_model_factor = 1.
        if self.base_width * self.base_height > self.scale_max_area:
            scale_model_factor = (self.scale_max_area / (self.base_width * self.base_height)) ** 0.5

        self.scale_model_width = int(self.base_width * scale_model_factor)
        self.scale_model_height = int(self.base_height * scale_model_factor)

        # Compute min and max scaling rate
        self.min_scale_factor = np.power(self.scale_step, np.ceil(
            np.log((max(5 / self.base_width, 5 / self.base_height) * (1 + self.scale_padding))) / 0.0086))
        self.max_scale_factor = np.power(self.scale_step, np.floor(np.log((min(image.shape[0] / self.base_width,
                                                                               image.shape[
                                                                                   1] / self.base_height) * (
                                                                                       1 + self.scale_padding))) / 0.0086))

        self.train_scale(image, True)

    # 获取尺度样本
    def get_scale_sample(self, image):
        xsf = None
        for i in range(self.n_scales):
            # Size of subwindow waiting to be detect
            patch_width = self.base_width * self.scaleFactors[i] * self.currentScaleFactor
            patch_height = self.base_height * self.scaleFactors[i] * self.currentScaleFactor

            cx = self._roi[0] + self._roi[2] / 2.
            cy = self._roi[1] + self._roi[3] / 2.

            # Get the subwindow
            im_patch = extractImage(image, cx, cy, patch_width, patch_height)
            if self.scale_model_width > im_patch.shape[1]:
                im_patch_resized = cv2.resize(im_patch, (self.scale_model_width, self.scale_model_height), None, 0,
                                              0, 1)
            else:
                im_patch_resized = cv2.resize(im_patch, (self.scale_model_width, self.scale_model_height), None, 0,
                                              0, 3)

            mapp = {'sizeX': 0, 'sizeY': 0, 'numFeatures': 0, 'map': 0}
            mapp = fhog.getFeatureMaps(im_patch_resized, self.cell_size, mapp)
            mapp = fhog.normalizeAndTruncate(mapp, 0.2)
            mapp = fhog.PCAFeatureMaps(mapp)

            if i == 0:
                totalSize = mapp['numFeatures'] * mapp['sizeX'] * mapp['sizeY']
                xsf = np.zeros((totalSize, self.n_scales))

            # Multiply the FHOG results by hanning window and copy to the output
            FeaturesMap = mapp['map'].reshape((totalSize, 1))
            FeaturesMap = self.s_hann[0][i] * FeaturesMap
            xsf[:, i] = FeaturesMap[:, 0]

        return fftd(xsf, False, True)

    # 训练尺度估计器
    def train_scale(self, image, ini=False):
        xsf = self.get_scale_sample(image)

        # Adjust ysf to the same size as xsf in the first time
        if ini:
            totalSize = xsf.shape[0]
            self.ysf = cv2.repeat(self.ysf, totalSize, 1)

        # Get new GF in the paper (delta A)
        new_sf_num = cv2.mulSpectrums(self.ysf, xsf, 0, conjB=True)

        new_sf_den = cv2.mulSpectrums(xsf, xsf, 0, conjB=True)
        new_sf_den = cv2.reduce(real(new_sf_den), 0, cv2.REDUCE_SUM)

        if ini:
            self.sf_den = new_sf_den
            self.sf_num = new_sf_num
        else:
            # Get new A and new B
            self.sf_den = cv2.addWeighted(self.sf_den, (1 - self.scale_lr), new_sf_den, self.scale_lr, 0)
            self.sf_num = cv2.addWeighted(self.sf_num, (1 - self.scale_lr), new_sf_num, self.scale_lr, 0)

        self.update_roi()

    # 检测当前图像尺度
    def detect_scale(self, image):
        xsf = self.get_scale_sample(image)

        # Compute AZ in the paper
        add_temp = cv2.reduce(complexMultiplication(self.sf_num, xsf), 0, cv2.REDUCE_SUM)

        # compute the final y
        scale_response = cv2.idft(complexDivisionReal(add_temp, (self.sf_den + self.scale_lambda)), None,
                                  cv2.DFT_REAL_OUTPUT)

        # Get the max point as the final scaling rate
        # pv:响应最大值 pi:相应最大点的索引数组
        _, pv, _, pi = cv2.minMaxLoc(scale_response)

        return pi

    def hannc(self):
        hann2t, hann1t = np.ogrid[0:self.TARGET_IMG_SIZE_x, 0:self.TARGET_IMG_SIZE_y]
        hann1t = 0.5 * (1 - np.cos(2 * np.pi * hann1t / (self.TARGET_IMG_SIZE_y - 1)))
        hann2t = 0.5 * (1 - np.cos(2 * np.pi * hann2t / (self.TARGET_IMG_SIZE_x - 1)))
        hann2d = hann1t * hann2t
        hann = hann2d.astype(np.float32)
        return hann.T


    # 更新尺度
    def update_roi(self):
        # 跟踪框、尺度框中心
        cx = self._roi[0] + self._roi[2] / 2.
        cy = self._roi[1] + self._roi[3] / 2.

        # Recompute the ROI left-upper point and size
        self._roi[2] = self.base_width * self.currentScaleFactor
        self._roi[3] = self.base_height * self.currentScaleFactor

        # 因为返回的只有中心坐标，使用尺度和中心坐标调整目标框
        self._roi[0] = cx - self._roi[2] / 2.0
        self._roi[1] = cy - self._roi[3] / 2.0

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
        self.roi_n = cv2.resize(self.roi_n, [self.TARGET_IMG_SIZE_x, self.TARGET_IMG_SIZE_y])
        self.roi_n = self.roi_n * self.hann3
        cv2.imshow('3',self.roi_n.astype(np.uint8))
        self.features_n = self.get_features(self.roi_n)

    def getroi3(self, p):
        frame = self.frame.copy()
        print(p)
        return frame[int(p[1]):int(p[1]+p[3]), int(p[0]):int(p[0]+p[2]), :]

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





