import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import LinearLocator, FormatStrFormatter
from skimage.restoration import unwrap_phase

# reading image
img = cv2.imread('c3.bmp', 0)
# print "image", img.shape
ref = cv2.imread('r3.bmp', 0)

dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)
# print "dft ", dft.shape

# print "dft shift", dft_shift.shape
# for only FFT output
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

rows, cols = img.shape
crow = 178
ccol = 315
# create a mask first, center square is 1, remaining all zeros
mask = np.zeros((rows, cols, 1), np.uint8)

cv2.circle(mask, (ccol, crow), 30, 1, thickness=-1)
# print "mask", mask.shape
# print mask

# apply mask and inverse DFT
fshift = dft_shift * mask
# print fshift

f_ishift = np.fft.ifftshift(fshift)
# print fshift.shape
# print f_ishift.shape
img_back = cv2.idft(f_ishift)

# print img_back.shape

img_back_mag, img_phase_var = cv2.cartToPolar(img_back[:, :, 0], img_back[:, :, 1])

# show images
plt.subplot(221), plt.imshow(img, cmap='gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222), plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT image'), plt.xticks([]), plt.yticks([])

plt.subplot(223), plt.imshow(img_back_mag, cmap='gray')
plt.title('Output image'), plt.xticks([]), plt.yticks([])

plt.subplot(224), plt.imshow(img_phase_var, cmap='gray')
plt.title('Phase image'), plt.xticks([]), plt.yticks([])

# plt.show()

# for refernece
dft = cv2.dft(np.float32(ref), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)

# for only FFT output
# performing fft on the image
f = np.fft.fft2(ref)
# performing shift
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

rows, cols = ref.shape
crow = 179
ccol = 316
# create a mask first, center square is 1, remaining all zeros
mask = np.zeros((rows, cols, 1), np.uint8)

cv2.circle(mask, (ccol, crow), 30, 1, thickness=-1)

# apply mask and inverse DFT
fshift = dft_shift * mask

f_ishift = np.fft.ifftshift(fshift)
ref_back = cv2.idft(f_ishift)

ref_back_mag, ref_phase_var = cv2.cartToPolar(ref_back[:, :, 0], ref_back[:, :, 1])

# print ref_phase_var
# show images
plt.subplot(221), plt.imshow(ref, cmap='gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222), plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT image'), plt.xticks([]), plt.yticks([])

plt.subplot(223), plt.imshow(ref_back_mag, cmap='gray')
plt.title('Output image'), plt.xticks([]), plt.yticks([])

plt.subplot(224), plt.imshow(ref_phase_var, cmap='gray')
plt.title('Phase image'), plt.xticks([]), plt.yticks([])

# plt.show()

# from operator import sub

# diff = map(sub, img_phase_var, ref_phase_var)

print "imh phase var", img_phase_var.shape

diff = []
temp = 0
temp1 = 0

# diff = np.subtract(ref_phase_var, img_phase_var) #for first image
diff = np.subtract(img_phase_var, ref_phase_var)  # for second image

print "len 1", len(diff)
print "len 2", len(diff[0])

counter = 0
for i in range(0, len(diff)):
    counter = counter + 1
    for j in range(0, len(diff[0])):
        if (diff[i][j] < 0):
            diff[i][j] = diff[i][j] + 6.28

# unwrapping

diff = unwrap_phase(diff)

# threshold


# avg = np.ma.average(diff, weights=range(307200,0,-1))
# avg = np.average(diff)

# To be done

# average of background ( where there is no cell, select the rectangle of background)
# subtract average of background from unwrapped inmage(whole) and then take absolute of that
# take average of the whole image and then threshold is weighted average




# print "avg",avg
for i in range(0, len(diff)):
    for j in range(0, len(diff[0])):
        if (diff[i][j] < 1.4):  # avg = 0.82
            # if (diff[i][j] < 3.2):
            diff[i][j] = 0

print diff.shape

# Gaussian Filter
# diff = cv2.GaussianBlur(diff,(5,5),0)

# kernel = np.ones((5,5),np.float32)/25
# diff = cv2.filter2D(diff,-1,kernel)


# For boundary marking we can mark the boundaries and check the radius for each circle and check if it lies in ^.2 to 8.2 um
# magnification 25x ..
# 1 pixel = 3.2 * 3.2 um
# 60 * 80 um  is our field of view

plt.plot(diff)

cv2.imwrite("diff_with_unwrapp.png", diff)

plt.subplot(111), plt.imshow(diff)
plt.pcolormesh(diff)
plt.colorbar()
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()

fig = plt.figure()
ax = fig.gca(projection='3d')
X = np.arange(0, 640, 0.25)
Y = np.arange(0, 480, 0.25)

X, Y = np.meshgrid(X, Y)
R = np.sqrt(X ** 2 + Y ** 2)
# Z = np.sin(R)
Z = abs(diff)
surf = ax.plot_surface(X, Y, Z)
# , rstride=1, cstride=1, cmap=cm.coolwarm,
# linewidth=0, antialiased=False)
ax.set_zlim(-1.01, 1.01)

ax.zaxis.set_major_locator(LinearLocator(10))
ax.zaxis.set_major_formatter(FormatStrFormatter('%.02f'))

fig.colorbar(surf, shrink=0.5, aspect=5)

plt.show()
