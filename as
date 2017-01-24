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
for region in regionprops(label_image):
    # include big images
    if (region.area > 1500 and region.area < 7550):

        y1, x1, y2, x2 = region.bbox
        y1, x1, y2, x2 = region.bbox

        print x1, y1




        # removal of cells on border
        if (x1 < 10):
            print "corner"
            continue
        if (y1 < 10):
            print "corner"
            continue
        if ( x2 > image.shape[1] -20 ):
            print "corner"
            continue
        if (y2 >image.shape[0] - 20):
            print "corner"
            continue

        # divide the rectangle into two subparts
        sidey = y2 - y1
        sidex = x2 - x1

        if (sidey > sidex * 1.2 and sidey < sidex * 2.5):
            rectangle = True
            print "longitudnal Rectangle"
            print("Region", counter + 1, region.area)
            counter = counter + 2

            rect = mpatches.Rectangle((x1, y1), sidex, sidey / 2, fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)

            y1 = y1 + sidey / 2
            rect = mpatches.Rectangle((x1, y1), sidex, sidey / 2, fill=False, edgecolor='red',
                                      linewidth=2)
            ax.add_patch(rect)

        elif (sidex > sidey * 1.2 and sidex < sidey * 2.5):
            rectangle = True
            print "lateral Rectangle"
            print("Region", counter + 1, region.area)
            counter = counter + 2

            rect = mpatches.Rectangle((x1, y1), sidex / 2, sidey, fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)

            x1 = x1 + sidex/2
            rect = mpatches.Rectangle((x1, y1), sidex / 2, sidey, fill=False, edgecolor='red',
                                      linewidth=2)
            ax.add_patch(rect)

        else:
            print("Region", counter + 1, region.area)
            counter = counter + 1

            rect = mpatches.Rectangle((x1, y1), sidex, sidey, fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)

            mask[x1:x2,y1:y2] = image[x1:x2,y1:y2]



# cv2.imwrite('chintan_proce.bmp',mask )
# print("counter", counter)

cv2.imshow("MARKED", mask)
cv2.waitKey(0)



plt.show()


# cells which are diagonal divide them by 2 and then add 1 to the counter
