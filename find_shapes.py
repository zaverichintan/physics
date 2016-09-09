# import the necessary packages
import numpy as np
from matplotlib import pyplot as plt

import cv2


# load the image
image = cv2.imread("finding_shapes_example.png")
# image = cv2.imread("diff.bmp")

# find all the 'black' shapes in the image
lower = np.array([0, 0, 0])
upper = np.array([15, 15, 15])
shapeMask = cv2.inRange(image, lower, upper)


# find the contours in the mask
(cnts, _) = cv2.findContours(shapeMask.copy(), cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
print "I found %d black shapes" % (len(cnts))
# cv2.imshow("Mask", shapeMask)
plt.subplot(111),plt.imshow(shapeMask)
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()

# loop over the contours
for c in cnts:
    # draw the contour and show it
    cv2.drawContours(image, [c], -1, (0, 255, 0), 2)
    plt.subplot(111), plt.imshow(image)
    plt.title('Contours'), plt.xticks([]), plt.yticks([])
    plt.show()