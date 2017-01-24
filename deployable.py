import cv2
from matplotlib import pyplot as plt
from skimage.restoration import unwrap_phase
import numpy as np
from skimage.filters import threshold_otsu

globvar_avg = 0

image_num = '21'


# reading image form url
# req = urllib.urlopen('http://olbx.in/physics/8.bmp')
# arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
# img = cv2.imdecode(arr,0) # 'load it as it is'

# reading image
img = cv2.imread('images/adv/' + image_num + '.bmp', 0)
# print "image", img.shape
ref = cv2.imread('images/r2.bmp', 0)
# ref = cv2.imread('images/malaria/positive/r1.bmp', 0)

dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)

# for only FFT output
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

rows, cols = img.shape
crow = 172
ccol = 320

# create a mask first, center square is 1, remaining all zeros
mask = np.zeros((rows, cols, 1), np.uint8)

cv2.circle(mask, (ccol, crow), 30, 1, thickness=-1)

# apply mask and inverse DFT
fshift = dft_shift * mask
f_ishift = np.fft.ifftshift(fshift)
img_back = cv2.idft(f_ishift)

fshift_mag, fshift_phase_var =  cv2.cartToPolar(fshift[:, :, 0], fshift[:, :, 1])
img_back_mag, img_phase_var = cv2.cartToPolar(img_back[:, :, 0], img_back[:, :, 1])

# show images
plt.subplot(221), plt.imshow(img, cmap='gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222), plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT image'), plt.xticks([]), plt.yticks([])

plt.subplot(223), plt.imshow(fshift_mag, cmap='gray')
plt.title('Output image'), plt.xticks([]), plt.yticks([])

plt.subplot(224), plt.imshow(img_phase_var, cmap='gray')
plt.title('Phase image'), plt.xticks([]), plt.yticks([])

plt.show()

# for refernece
dft = cv2.dft(np.float32(ref), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)

# for only FFT output
# performing fft on the image
f = np.fft.fft2(ref)
# performing shift
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

crow = 172
ccol = 320

# create a mask first, center square is 1, remaining all zeros
mask = np.zeros((rows, cols, 1), np.uint8)
cv2.circle(mask, (ccol, crow), 30, 1, thickness=-1)

# apply mask and inverse DFT
fshift = dft_shift * mask

f_ishift = np.fft.ifftshift(fshift)
ref_back = cv2.idft(f_ishift)

fshift_mag, fshift_phase_var =  cv2.cartToPolar(fshift[:, :, 0], fshift[:, :, 1])
ref_back_mag, ref_phase_var = cv2.cartToPolar(ref_back[:, :, 0], ref_back[:, :, 1])

# show images
plt.subplot(221), plt.imshow(ref, cmap='gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(222), plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT image'), plt.xticks([]), plt.yticks([])

plt.subplot(223), plt.imshow(fshift_mag, cmap='gray')
plt.title('Output image'), plt.xticks([]), plt.yticks([])

plt.subplot(224), plt.imshow(ref_phase_var, cmap='gray')
plt.title('Phase image'), plt.xticks([]), plt.yticks([])

plt.show()

diff = []
diff1 = []
diff2 = []
temp = 0
temp1 = 0

diff = np.subtract(ref_phase_var, img_phase_var)  # for phase1 - phase2
diff1 = np.subtract(ref_phase_var, img_phase_var)  # for phase1 - phase2
diff2= np.subtract( img_phase_var, ref_phase_var)  # for phase2 - phase1

counter = 0

for i in range(0, len(diff)):
    counter = counter + 1
    for j in range(0, len(diff[0])):
        if (diff[i][j] < 0):
            diff[i][j] = diff[i][j] + 6.28

for i in range(0, len(diff1)):
    counter = counter + 1
    for j in range(0, len(diff1[0])):
        if (diff1[i][j] < 0):
            diff1[i][j] = diff1[i][j] + 6.28

for i in range(0, len(diff2)):
    counter = counter + 1
    for j in range(0, len(diff2[0])):
        if (diff2[i][j] < 0):
            diff2[i][j] = diff2[i][j] + 6.28

diff = unwrap_phase(diff)   # unwrapping

diff1 = unwrap_phase(diff1)   # unwrapping
diff2 = unwrap_phase(diff2)   # unwrapping

min_diff1, min_diff2 = diff1.min(),diff2.min()


min_diff1,min_diff2 = np.average(diff1),np.average(diff2)

print "min1", min_diff1, "min2",  min_diff2

diff1 = np.subtract(diff1, min_diff1 )
diff2 = np.subtract(diff2, min_diff2 )

# threshold

# avg = np.ma.average(diff, weights=range(307200,0,-1))
# avg = np.average(diff)


# average of background ( where there is no cell, select the rectangle of background)
# subtract average of background from unwrapped inmage(whole) and then take absolute of that
# take average of the whole image and then threshold is weighted average

plt.close("all")
# print "avg", globvar_avg
# for i in range(0, len(diff)):
#     for j in range(0, len(diff[0])):
#         diff[i][j] = diff[i][j] - globvar_avg
a = 1.2
b = 1.2
# local average

local_avg = np.average(diff) * a

local_avg1 = np.average(diff1) * a
local_avg2 = np.average(diff2) * b

print "avg 1", local_avg1
print "avg 2", local_avg2

for i in range(0, len(diff)):
    for j in range(0, len(diff[0])):
        if (diff[i][j] < local_avg):
            diff[i][j] = 0


for i in range(0, len(diff1)):
    for j in range(0, len(diff1[0])):
        if (diff1[i][j] < local_avg1):
            diff1[i][j] = local_avg1


for i in range(0, len(diff2)):
    for j in range(0, len(diff2[0])):
        if (diff2[i][j] < local_avg2):
            diff2[i][j] = local_avg2


# res = np.float32(diff)
# scaling_factor = np.float32(255 / 6.28)
# res = res * scaling_factor

# For boundary marking we can mark the boundaries and check the radius for each circle and check if it lies in ^.2 to 8.2 um
# magnification 25 x 1 pixel = 3.2 * 3.2 um
# 60 * 80 um  is our field of view

diff3 = diff1 + diff2
min_diff3 = diff3.min()

# min_diff3 = np.average(diff3)

print "min3 ",  min_diff3
diff3 = np.subtract(diff3, min_diff3 )

c = 2.1

local_avg3 = np.average(diff3) * c
print "avg 3 ", local_avg3

for i in range(0, len(diff3)):
    for j in range(0, len(diff3[0])):
        if (diff3[i][j] < local_avg3):
            diff3[i][j] = 0


plt.subplot(211), plt.imshow(diff1)
plt.subplot(212), plt.imshow(diff2)


res = np.float32(diff3)
max_diff = np.max(diff3)
scaling_factor = np.float32(255 / max_diff)
res = res * scaling_factor

# cv2.imwrite('images/adv/phasemaps/diff_with_unwrapp-' + image_num + '.png', diff3)
cv2.imwrite('diff_with_unwrapp.png', res)

# plt.pcolormesh(diff)
# plt.colorbar()
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()

plt.subplot(111), plt.imshow(diff3, cmap='gray')
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()


#
# np_diff3 = x = np.array(diff3, dtype=np.float)
# grad_diff3 = np.gradient(np_diff3)
#
# cv2.imshow("gradient", grad_diff3)
# cv2.waitKey(0)

# finding shapes



import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.measure import regionprops
from skimage.morphology import closing, square
from skimage.segmentation import clear_border


# image = cv2.imread('diff_with_unwrapp.png', 0)
image = res/255.

print "max", image.max()
rows, cols = image.shape
mask = np.zeros((rows, cols), np.uint8)

# apply threshold
thresh = threshold_otsu(image)
print "thresh", thresh

bw = closing(image > thresh, square(3))

# remove artifacts connected to image border
cleared = bw.copy()
clear_border(cleared)

# label image regions
label_image = label(cleared)
borders = np.logical_xor(bw, cleared)
label_image[borders] = -1
image_label_overlay = label2rgb(label_image, image=image)

cv2.imshow("labelled" , image_label_overlay)
cv2.waitKey(0)


fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(12, 12))
ax.imshow(image_label_overlay)

counter = 0

rectangle = False
contour_list = []

for region in regionprops(label_image):
    # include big images
    if (region.area > 1500 and region.area < 5550):
        y1, x1, y2, x2 = region.bbox

        # removal of cells on border
        if (x1 < 10):
            print "corner"
            continue
        if (y1 < 10):
            print "corner"
            continue
        if ( x2 > image.shape[1] -5 ):
            print "corner"
            continue
        if (y2 >image.shape[0] - 5):
            print "corner"
            continue

        # print x1, y1, x2, y2
        # divide the rectangle into two subparts
        sidex, sidey = x2 - x1,y2 - y1

        if (sidey > sidex * 1.5 and sidey < sidex * 2.1):
            rectangle = True
            print "longitudnal Rectangle"
            print("Region", counter + 1, region.area)
            counter = counter + 2
            sidey = sidey/2
            contour_list.append([[x1,y1],[x2,y1+sidey]])
            contour_list.append([[x1,y1+sidey],[x2,y2]])

        elif (sidex > sidey * 1.5 and sidex < sidey * 2.1):
            rectangle = True
            print "lateral Rectangle"
            print("Region", counter + 1, region.area)
            counter = counter + 2
            sidex = sidex/2
            contour_list.append([x1,y1,x1+sidex,y2])
            contour_list.append([[x1+sidex,y1],[x2,y2]])
        else:
            print("Region", counter + 1, region.area)
            counter = counter + 1
            contour_list.append([[x1,y1],[x2,y2]])
            # mask[x1:x2,y1:y2] = image[x1:x2,y1:y2]

plt.show()
print "no. of cells",len(contour_list)

for i in range(0, len(contour_list)):
    a = (contour_list[i][0][0],contour_list[i][0][1])
    b = (contour_list[i][1][0], contour_list[i][1][1])
    print a, b

    cv2.rectangle(image_label_overlay,a,b,(0,255,0),2)

plt.subplot(111), plt.imshow(image_label_overlay)
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()
