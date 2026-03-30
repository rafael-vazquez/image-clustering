

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics.cluster import contingency_matrix
from scipy.stats import skew, kurtosis


def bayes_mosaic(img):
    """Constructs the Bayes' mosaic by partitioning the input image into four quadrants.

    Args:
        img (array): Input image.

    Returns:
        img_00: 1st quadrant of the Bayes mosaic.
        img_01: 2nd quadrant of the Bayes mosaic.
        img_10: 3rd quadrant of the Bayes mosaic.
        img_11: 4th quadrant of the Bayes mosaic.
    """

    img_00 = img[0::2, 0::2]  # Odd row, odd column (blue)
    img_01 = img[0::2, 1::2]  # Odd row, even column (green 1)
    img_10 = img[1::2, 0::2]  # Even row, odd column (green 2)
    img_11 = img[1::2, 1::2]  # even row, even column (red)

    return img_00, img_01, img_10, img_11


def metrics_calculation(img, imgf, noise):
    """
    Computes the expected metrics required for subsequent clustering operations.

    Args:
        img (array): Orginal image.
        imgf (array): Image filtered using a denoising algorithm.
        noise (array): Noise component extracted from the image.

    Returns:
        psnr (float): Peak Signal-to-Noise Ratio (PSNR) between the original and filtered image.
        ssim (float): Structural Similarity Index (SSIM) between the original image and its noise.
        mean (float): Mean value of the noise.
        median (float): Median value of the noise.
        var (float): Variance of the noise.
        ske (float): Skewness of the noise.
        kur (float): Kurtosis of the noise.
    """

    # Calculation of metrics
    psnr = round(peak_signal_noise_ratio(img, imgf, data_range=255), 4)
    score, diff = structural_similarity(img, noise, full=True, data_range=255)
    ssim = round(score, 4)
    mean = round(np.mean(noise), 4)
    median = round(np.median(noise), 4)
    var = round(np.var(noise), 4)
    ske = round(skew(noise.flatten()), 4)
    kur = round(kurtosis(noise.flatten()), 4)

    return psnr, ssim, mean, median, var, ske, kur


def purity(y_true, y_pred):
    """
    Computes the contingency matrix, also referred to as the confusion matrix,
    and derives the corresponding purity metric.

    Args:
        y_true (array): Ground truth labels.
        y_pred (array): Predicted labels.

    Returns:
        purity (float): Purity score derived from the contingency matrix.
    """
    # Contingency matrix calculation
    cm = contingency_matrix(y_true, y_pred)

    # Purity calculation
    purity = np.sum(np.amax(cm, axis=0)) / np.sum(cm)

    return purity
