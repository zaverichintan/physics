import cv2
from matplotlib import pyplot as plt

img = cv2.imread('diff_with_unwrapp.png', 0)
print img
img = img / 255.

import numpy as np
np.set_printoptions(threshold=np.nan)


plt.plot(img)
plt.subplot(111), plt.imshow(img)
plt.pcolormesh(img)
plt.colorbar()
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()

from skimage import io, filters

image = img

edges = filters.sobel(image)

# sobel to check the circularity of cells edges

io.imshow(edges)
io.show()