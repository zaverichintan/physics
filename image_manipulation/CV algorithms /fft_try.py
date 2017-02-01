import cv2
from matplotlib import pyplot as plt
from skimage.restoration import unwrap_phase
import numpy as np

image_num = '7'



# reading image
img = cv2.imread('images/adv/' + image_num + '.bmp', 0)
# print "image", img.shape

dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)

# for only FFT output
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

rows, cols = img.shape
crow = 320
ccol = 240
# crow = 308
# ccol = 388

# create a mask first, center square is 1, remaining all zeros
# mask = np.zeros((rows, cols, 1), np.uint8)
# cv2.circle(mask, (ccol, crow), 5,  1, thickness=-1)


mask = np.ones((rows, cols, 1), np.uint8)
cv2.circle(mask, (ccol, crow), 25,  0, thickness=-1)

# apply mask and inverse DFT
fshift = dft_shift * mask
f_ishift = np.fft.ifftshift(fshift)
img_back = cv2.idft(f_ishift)
print img_back
img_back_mag, img_phase_var = cv2.cartToPolar(img_back[:, :, 0], img_back[:, :, 1])

counter = 0
avg = np.average(img)
print "averae", avg


avg = np.average(img_phase_var)
print "averae", avg


# show images
plt.subplot(221), plt.imshow(img, cmap='gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222), plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT image'), plt.xticks([]), plt.yticks([])

plt.subplot(223), plt.imshow(img_back_mag, cmap='gray')
plt.title('Output image'), plt.xticks([]), plt.yticks([])

plt.subplot(224), plt.imshow(img_phase_var, cmap='gray')
plt.title('Phase image'), plt.xticks([]), plt.yticks([])

plt.show()
