import numpy as np
import cv2
fgbg = cv2.BackgroundSubtractorMOG()
image = cv2.imread('chintan.bmp')

print image.shape[0]


fgmask = fgbg.apply(image)
cv2.imshow('frame',fgmask)
cv2.waitKey(0)



#
#
#
# import cv2
# import matplotlib.patches as mpatches
# import matplotlib.pyplot as plt
# import numpy as np
# from skimage.color import label2rgb
# from skimage.filters import threshold_otsu
# from skimage.measure import label
# from skimage.measure import regionprops
# from skimage.morphology import closing, square
# from skimage.segmentation import clear_border
#
# # img = cv2.imread('diff_after_thr.png', 0)
#
# # image = cv2.imread('images/adv/phasemaps/diff_with_unwrapp-7.png', 0)
# image = cv2.imread('chintan.bmp', 0)
#
# print image.shape[0]
#
# # apply threshold
# thresh = threshold_otsu(image)
# print thresh
# bw = closing(image > thresh, square(3))
#
# # remove artifacts connected to image border
# cleared = bw.copy()
# clear_border(cleared)
#
# # label image regions
# label_image = label(cleared)
# borders = np.logical_xor(bw, cleared)
# label_image[borders] = -1
# image_label_overlay = label2rgb(label_image, image=image)
#
# fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(12, 12))
# ax.imshow(image_label_overlay)
#
# counter = 0
# rectangle = False
# for region in regionprops(label_image):
#
#     # include big images
#     if (region.area > 1500 and region.area < 7550):
#
#         minr, minc, maxr, maxc = region.bbox
#         print minc, minr
#         # removal of cells on border
#         if (minc < 10):
#             print "corner"
#             continue
#         if (minr < 10):
#             print "corner"
#             continue
#         if ( maxc > image.shape[1] -20 ):
#             print "corner"
#             continue
#         if (maxr >image.shape[0] - 20):
#             print "corner"
#             continue
#
#         # divide the rectangle into two subparts
#         sider = maxr - minr
#         sidec = maxc - minc
#
#         if (sider > sidec * 1.2 and sider < sidec * 2.5):
#             rectangle = True
#             print "longitudnal Rectangle"
#             print("Region", counter + 1, region.area)
#             counter = counter + 2
#
#             rect = mpatches.Rectangle((minc, minr), sidec, sider / 2, fill=False, edgecolor='red', linewidth=2)
#             ax.add_patch(rect)
#
#             rect = mpatches.Rectangle((minc, minr + sider / 2), sidec, sider / 2, fill=False, edgecolor='red',
#                                       linewidth=2)
#             ax.add_patch(rect)
#
#         elif (sidec > sider * 1.2 and sidec < sider * 2.5):
#             rectangle = True
#             print "lateral Rectangle"
#             print("Region", counter + 1, region.area)
#             counter = counter + 2
#
#             rect = mpatches.Rectangle((minc, minr), sidec / 2, sider, fill=False, edgecolor='red', linewidth=2)
#             ax.add_patch(rect)
#
#             rect = mpatches.Rectangle((minc + sidec / 2, minr), sidec / 2, sider, fill=False, edgecolor='red',
#                                       linewidth=2)
#             ax.add_patch(rect)
#
#         else:
#             print("Region", counter + 1, region.area)
#             counter = counter + 1
#
#             rect = mpatches.Rectangle((minc, minr), sidec, sider,
#                                       fill=False, edgecolor='red', linewidth=2)
#             ax.add_patch(rect)
#
#
# cv2.imwrite('chintan_proce.bmp',image_label_overlay )
# print("counter", counter)
# plt.show()
#
#
# # ceels which are diagonal divide them by 2 and then add 1 to the counter
