import cv2
from matplotlib import pyplot as plt

# img = cv2.imread('diff_after_thr.png', 0)

# img = cv2.imread('images/adv/phasemaps/diff_with_unwrapp-10.png', 0)
img = cv2.imread('chintan.bmp', 0)


print img
img = img / float(255)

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