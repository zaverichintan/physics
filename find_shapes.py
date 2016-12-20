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

image = cv2.imread('images/adv/phasemaps/diff_with_unwrapp-10.png', 0)

# apply threshold
thresh = threshold_otsu(image)
print thresh
bw = closing(image > thresh, square(3))

# remove artifacts connected to image border
cleared = bw.copy()
clear_border(cleared)

# label image regions
label_image = label(cleared)
borders = np.logical_xor(bw, cleared)
label_image[borders] = -1
image_label_overlay = label2rgb(label_image, image=image)

fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(12, 12))
ax.imshow(image_label_overlay)

counter = 0
for region in regionprops(label_image):

    counter = counter + 1

    # include big images
    if (region.area > 150 and region.area < 5500):
        print(region.area, "yes")
        # draw rectangle around segmented coins
        minr, minc, maxr, maxc = region.bbox
        rect = mpatches.Rectangle((minc, minr), maxc - minc, maxr - minr,
                                  fill=False, edgecolor='red', linewidth=2)
        ax.add_patch(rect)

print("counter", counter)
plt.show()