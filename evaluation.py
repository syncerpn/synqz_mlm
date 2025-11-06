import torch
import math
import numpy as np
import cv2

def calculate(tag, y, yt):
    if   tag == "psnr_2x_f": return calculate_psnr(y, yt, 2, 1.0)
    elif tag == "psnr_2x_rgb": return calculate_psnr(y, yt, 2, 255.0)
    elif tag == "psnr_3x_rgb": return calculate_psnr(y, yt, 3, 255.0)
    elif tag == "psnr_4x_rgb": return calculate_psnr(y, yt, 4, 255.0)
    elif tag == "psnr_2x_rgbf": return calculate_psnr(y, yt, 2, 1.0)
    elif tag == "psnr_3x_rgbf": return calculate_psnr(y, yt, 3, 1.0)
    elif tag == "psnr_4x_rgbf": return calculate_psnr(y, yt, 4, 1.0)
    elif tag == "ssim_2x": return calculate_ssim(y, yt, 2)
    elif tag == "top1": return calculate_topk(y, yt, 1)
    elif tag == "top5": return calculate_topk(y, yt, 5)
    else: assert False, "[erro] unknown evaluation tag"

def calculate_psnr(sr, hr, scale=2, rgb_range=1.0):
    if hr.nelement() == 1: return 0

    diff = (sr - hr).data.div_(rgb_range)

    if diff.size(1) > 1:
        gray_coeffs = [65.738, 129.057, 25.064]
        convert = diff.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256
        diff = diff.mul(convert).sum(dim=1)

    valid = diff[..., scale:-scale, scale:-scale]
    mse = valid.pow(2).mean()

    return torch.as_tensor(-10 * math.log10(mse))

def calculate_ssim(img1, img2, scale=2):
    img1 = img1.cpu().detach().data.numpy()
    img2 = img2.cpu().detach().data.numpy()

    img1 = np.transpose(img1, (2,3,1,0)) * 255.
    img2 = np.transpose(img2, (2,3,1,0)) * 255.

    assert img1.shape == img2.shape, "[erro] images must have the same dimenstions"

    ssims = []

    for b in range(img1.shape[3]):
        img1_y = img1[scale:-scale, scale:-scale, :, b]
        img2_y = img2[scale:-scale, scale:-scale, :, b]

        if   img1_y.shape[2] == 1:
            img1_y = img1_y.squeeze()
            img2_y = img2_y.squeeze()

        elif img1_y.shape[2] == 3:
            img1_y = np.dot(img1_y, [65.738, 129.057, 25.064]) / 255. + 16.0
            img2_y = np.dot(img2_y, [65.738, 129.057, 25.064]) / 255. + 16.0

        ssims.append(torch.as_tensor(ssim(img1_y, img2_y)))

    return torch.as_tensor(ssims)

def ssim(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_topk(y, g, k):
    acc = torch.sum(torch.argmax(y, axis=1) == g)
    return acc

print("[ ok ] Module 'evaluation'")