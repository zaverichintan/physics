import cv2
import numpy as np
from matplotlib import pyplot as plt

#reading image 
img = cv2.imread('r1.bmp',0)
# performing fft on the image
f = np.fft.fft2(img)
# performing shift 
fshift = np.fft.fftshift(f)
print fshift

magnitude_spectrum = 20*np.log(np.abs(fshift))

# input image
plt.subplot(121),plt.imshow(img, cmap = 'gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])
# processed image
plt.subplot(122),plt.imshow(magnitude_spectrum, cmap = 'gray')
plt.title('Magnitude Spectrum'), plt.xticks([]), plt.yticks([])

plt.show()