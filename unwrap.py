import cv2
import numpy as np
from matplotlib import pyplot as plt

#reading image 
img = cv2.imread('phase_unwrapped.bmp',0)
print "image",img.shape

dft = cv2.dft(np.float32(img),flags = cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)
print "dft ", dft.shape

print "dft shift", dft_shift.shape
#for only FFT output
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20*np.log(np.abs(fshift))

rows, cols = img.shape
crow = 179
ccol = 316
# create a mask first, center square is 1, remaining all zeros
mask = np.zeros((rows,cols,1), np.uint8)

cv2.circle(mask,(ccol,crow),30,1,thickness=-1)
print "mask",mask.shape
# print mask

# apply mask and inverse DFT
fshift = dft_shift

f_ishift = np.fft.ifftshift(fshift)
print fshift.shape
print f_ishift.shape
img_back = cv2.idft(f_ishift)

print img_back.shape

# img_back_mag = cv2.magnitude(img_back[:,:,0],img_back[:,:,1])
# img_phase_var = cv2.phase(img_back[:,:,0],img_back[:,:,1])
img_back_mag , img_phase_var = cv2.cartToPolar(img_back[:,:,0],img_back[:,:,1])



diff =[]
temp = 0 
temp1=0

diff = img_phase_var

# unwrapping
#np.unwrap(diff)


for i in range(0,len(diff)):
	for j in range(0,len(diff[0])):
		if ( diff[i][j] < 0 ):
			diff[i][j] = diff[i][j] + 6.28

avg = np.ma.average(diff)
print "avg",avg
# for i in range(0,len(diff)):
# 	for j in range(0,len(diff[0])):
# 		if ( diff[i][j] < avg ):
# 			diff[i][j] = avg
print diff.shape

#show images
plt.subplot(221),plt.imshow(img, cmap = 'gray')

plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222),plt.imshow(magnitude_spectrum, cmap = 'gray')
plt.title('FFT image'), plt.xticks([]), plt.yticks([])

plt.subplot(223),plt.imshow(img_back_mag, cmap = 'gray')
plt.title('Output image'), plt.xticks([]), plt.yticks([])

plt.subplot(224),plt.imshow(diff)
plt.title('Phase image'), plt.xticks([]), plt.yticks([])

plt.show()