import cv2
from matplotlib import pyplot as plt

a = -5.5
print abs(a)

img = cv2.imread('diff_after_thr.png', 0)

plt.plot(img)
plt.subplot(111), plt.imshow(img)
plt.pcolormesh(img)
plt.colorbar()
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()
