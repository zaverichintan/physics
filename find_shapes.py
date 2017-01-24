import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.measure import regionprops
from skimage.morphology import closing, square
from skimage.segmentation import clear_border


import warnings
warnings.filterwarnings("ignore")

# img = cv2.imread('diff_after_thr.png', 0)

# image = cv2.imread('images/adv/phasemaps/diff_with_unwrapp-7.png', 0)
# image = cv2.imread('chintan.bmp', 0)
image = cv2.imread('diff_with_unwrapp.png', 0)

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



# cv2.imwrite('chintan_proce.bmp',mask )
# print("counter", counter)

# cv2.imshow("MARKED", mask)
# cv2.waitKey(0)
#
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
