import cv2
import numpy as np

import torchvision.models as models
from torch.autograd import Variable
import torchvision.transforms as transforms

def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

TARGET_IMG_SIZE = 60
model = models.vgg16(pretrained=True).features[:5]  # 其实就是定位到第28层，对照着上面的key看就可以理解
model = model.eval()  # 一定要有这行，不然运算速度会变慢（要求梯度）而且会影响结果


def hann():
    hann2t, hann1t = np.ogrid[0:TARGET_IMG_SIZE, 0:TARGET_IMG_SIZE]
    hann1t = 0.5 * (1 - np.cos(2 * np.pi * hann1t / (TARGET_IMG_SIZE - 1)))
    hann2t = 0.5 * (1 - np.cos(2 * np.pi * hann2t / (TARGET_IMG_SIZE - 1)))
    hann2d = hann2t * hann1t
    hann = hann2d.astype(np.float32)
    return hann

hann1 = hann()
hann = cv2.merge([hann1, hann1, hann1])
# 特征提取
def extract_feature(model, img):
    model.eval()  # 必须要有，不然会影响特征提取结果

    # img = Image.open(imgpath)  # 读取图片
    # img = cv2.resize(img, [TARGET_IMG_SIZE, TARGET_IMG_SIZE])

    tensor = transforms.ToTensor()(normalization(img)) # 将图片转化成tensor
    tensor = tensor.unsqueeze(0)
    result = model(Variable(tensor))
    result_npy = result.data.numpy()  # 保存的时候一定要记得转成cpu形式的，不然可能会出错
    cv2.imshow('1', normalization(np.sum(result_npy[0], 0)))
    return result_npy[0]  # 返回的矩阵shape是[1, 512, 14, 14]，这么做是为了让shape变回[512, 14,14]

x = 1

# if __name__ == "__main__":
#     gVideoDevice = cv2.VideoCapture(-1)
#     while True:
#         CapStatus, frame = gVideoDevice.read()
#         ans = extract_feature(model, frame)
#         print('1')
#
#         cv2.waitKey(1)
#         # plt.imshow(ans[0])




