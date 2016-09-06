import cv2
import numpy as np
from matplotlib import pyplot as plt
# import Image

#reading image 

im = cv2.imread('c1.bmp')
height,width,depth = im.shape
circle_img = np.zeros((height,width), np.uint8)
cv2.circle(circle_img,(width/2,height/2),30,1,thickness=-1)

masked_data = cv2.bitwise_and(im, im, mask=circle_img)

print masked_data
# cv2.imshow("masked", masked_data)
# cv2.waitKey(0)


