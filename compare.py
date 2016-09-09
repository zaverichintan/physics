# import the necessary packages
import numpy as np
from matplotlib import pyplot as plt
import cv2

# load the image
image = cv2.imread("diff.bmp",0)
image2 = cv2.imread("diff2.bmp",0)



plt.subplot(221),plt.imshow(image)
plt.title('Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222),plt.imshow(image2)
plt.title('Unwrapped'), plt.xticks([]), plt.yticks([])



plt.show()
