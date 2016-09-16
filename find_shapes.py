# import the necessary packages
import numpy as np
from matplotlib import pyplot as plt

import cv2


# load the image
image = cv2.imread("finding_shapes_example.png")
# image = cv2.imread("diff_with_unwrapp.bmp")

# find all the 'black' shapes in the image
lower = np.array([0, 0, 0])
upper = np.array([15, 15, 15])
shapeMask = cv2.inRange(image, lower, upper)


# find the contours in the mask
(cnts, _) = cv2.findContours(shapeMask.copy(), cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
print "I found %d black shapes" % (len(cnts))


plt.subplot(211),plt.imshow(image)
plt.title('Image'), plt.xticks([]), plt.yticks([])

plt.subplot(212),plt.imshow(shapeMask)
plt.title('Masked Image'), plt.xticks([]), plt.yticks([])
plt.show()

# loop over the contours
for c in cnts:
    # draw the contour and show it
    cv2.drawContours(image, [c], -1, (0, 255, 0), 2)

plt.subplot(111), plt.imshow(image)
plt.title('Contours'), plt.xticks([]), plt.yticks([])
plt.show()
# im = cv2.imread('test.jpg')
# imgray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# ret, thresh = cv2.threshold(imgray, 127, 255, 0)
# contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
#
# cv2.drawContours(image,contours,-1,(0,255,0),3)
#
# print len(contours)