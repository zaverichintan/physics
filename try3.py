import cv2
import numpy as np
from matplotlib import pyplot as plt
# import Image

#reading image 
img = cv2.imread('c1.bmp')
print img

# performing fft on the image
f = np.fft.fft2(img)
# performing shift 
fshift = np.fft.fftshift(f)
rows,cols,dep = fshift.shape
print rows, cols, dep

#operations to remove some parts
#rows, cols = img.shape
height,width,depth = img.shape
#crow,ccol = rows/2 , cols/2
# crow = 176
# ccol = 316
# fshift[crow-30:crow+30, ccol-30:ccol+30] = 0

circle_img = np.zeros((height,width), np.uint8)
cv2.circle(circle_img,(width/2,height/2),30,1,thickness=-1)

#fshift = cv2.bitwise_and(fshift, fshift, mask=circle_img)


f_ishift = np.fft.ifftshift(fshift)
img_back = np.fft.ifft2(f_ishift)
img_back = cv2.magnitude(img_back[:,:,0],img_back[:,:,1])

#img_back = np.abs(img_back)


#plotting 

plt.subplot(131),plt.imshow(img, cmap = 'gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])
plt.subplot(132),plt.imshow(img_back, cmap = 'gray')
plt.title('Image after HPF'), plt.xticks([]), plt.yticks([])
plt.subplot(133),plt.imshow(fshift, cmap = 'gray')
plt.title('Result'), plt.xticks([]), plt.yticks([])

plt.show()

