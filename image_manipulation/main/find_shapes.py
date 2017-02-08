import math

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.measure import regionprops
from skimage.morphology import closing, square
from skimage.segmentation import clear_border

np.set_printoptions(threshold=np.nan)
image = cv2.imread('../../old_image/diff_with_unwrapp.png', 0)
# image = cv2.imread('diff_with_unwrapp.png', 0)

image = image / 1.

plt.subplot(111), plt.imshow(image)
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()



rows, cols = image.shape
mask = np.zeros((rows, cols), np.uint8)
# apply threshold
thresh = threshold_otsu(image)
print "thresh", thresh
# thresh = 75
bw = closing(image > thresh, square(3))

# remove artifacts connected to image border
cleared = bw.copy()
clear_border(cleared)

# label image regions
label_image = label(cleared)
borders = np.logical_xor(bw, cleared)
label_image[borders] = -1
image_label_overlay = label2rgb(label_image, image=image)

counter = 0

rectangle = False
contour_list = []

# identifying regions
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

        # divide the rectangle into two subparts
        sidex, sidey = x2 - x1,y2 - y1

        if (sidey > sidex * 1.5 and sidey < sidex * 2.1):
            rectangle = True
            print "longitudnal Rectangle"
            print("Region", counter + 1, "Sides",sidey, sidex)

            counter = counter + 2
            sidey = sidey/2
            contour_list.append([[x1,y1],[x2,y1+sidey]]) #rectangle 1
            contour_list.append([[x1,y1+sidey],[x2,y2]]) #rectangle 2

        elif (sidex > sidey * 1.5 and sidex < sidey * 2.1):
            rectangle = True
            print "lateral Rectangle"
            print("Region", counter + 1, "Sides",sidey, sidex)
            counter = counter + 2
            sidex = sidex/2
            contour_list.append([x1,y1,x1+sidex,y2]) #rectangle 1
            contour_list.append([[x1+sidex,y1],[x2,y2]]) #rectangle 2

        elif (sidey > sidex  * 0.8 and sidey < sidex * 1.1):
            print("Region", counter + 1, "Sides",sidey, sidex)
            counter = counter + 1
            contour_list.append([[x1,y1],[x2,y2]]) #square

plt.show()

for i in range(0, len(contour_list)):
    a = (contour_list[i][0][0],contour_list[i][0][1])
    b = (contour_list[i][1][0], contour_list[i][1][1])
    print a, b

    cv2.rectangle(image_label_overlay,a,b,(0,255,0),2)

cv2.imshow("Before", image_label_overlay)
cv2.waitKey(0)

counter = 0

############ Feature extraction##################
# wavelength
lam = 0.635e-6
# Refractive index
Dn = 1 #or 0.1


# MAgnification
Mag = 40
# Area of pixel
Apixel = 3.2e-6 * 3.2e-6 / (Mag * Mag)

no_of_pixels = 0
phase = 0
factor = lam / (2 * np.pi * Dn)

rows, cols = image.shape
mask = np.zeros((rows, cols, 1), np.uint8)

import json
parameters = []

image = image / 255.

for i in range(0,len(contour_list)):
    max_thickness = 0
    a = (contour_list[i][0][0],contour_list[i][0][1]) # x,y
    b = (contour_list[i][1][0], contour_list[i][1][1])

    b_min, b_max = min(a[0],b[0]) ,max(a[0],b[0]) #y1, y2
    a_min, a_max = min(a[1],b[1]) ,max(a[1],b[1]) #x1, x2

    print a_min, a_max
    print b_min, b_max

    for j in range(a_min, a_max):
        for k in range(b_min, b_max):
            if(image[j][k] > 0):
                no_of_pixels = no_of_pixels + 1
                phase = phase + image[j][k]
                mask[j][k] = image[j][k]

    print "no", i, "no of pixel", no_of_pixels, "Usr-", a_min, b_min, a_max, b_max
    print "no", i, "phase", phase, "Usr-", a_min, b_min, a_max, b_max

    volume = phase * factor * Apixel
    area_projected = no_of_pixels * Apixel
    dia = 2 * np.sqrt(area_projected / np.pi)
    ROI = image[a_min:a_max, b_min:b_max]
    max_thickness = np.max(ROI)
    mean_thickness = float(np.average(ROI))
    std_thickness = float(ROI.std())
    gradientx, gradienty = np.gradient(ROI * factor, 4.65e-6 / Mag)
    gradientx = gradientx * gradientx
    gradienty = gradienty * gradienty
    g1 = np.sqrt(1 + gradientx + gradienty)
    CSA = Apixel * sum(sum(g1))
    SA = area_projected + CSA

    sphericity = math.pow(np.pi, 0.33333)
    sphericity = (sphericity * math.pow((6 * volume), 0.666666)) / SA

    a = 0
    if (no_of_pixels > 500):
        a = a + max_thickness
        parameters.append(
            {"Cell Number": i, "No of pixels:": no_of_pixels, "Volume": volume, "Area": area_projected,
             "Diameter": dia, "Standard Dev thickness": std_thickness, "Mean thickness": mean_thickness,
             "Max thickness": a, "CSA": CSA, "SA": SA, "Sphericity": sphericity})

    #
    # mout(ridx,1)=ff;
    # mout(ridx,2)=dia*1e6;
    # mout(ridx,3)=m_ht*1e6;
    # mout(ridx,4)=max_ht*1e6;
    # mout(ridx,5)=std_ht*1e6;
    # mout(ridx,6)=CV_ht;
    # mout(ridx,7)=PA*1e12;
    # mout(ridx,8)=CSA*1e12;
    # mout(ridx,9)=SA*1e12;
    # mout(ridx,10)=vol1*1e18;
    # mout(ridx,11)=ratio_PA_vol*1e-6;
    # mout(ridx,12)=SA*1e-7/vol1;
    # mout(ridx,13)=eccn;
    # mout(ridx,14)=Sphericity;
    # mout(ridx,15)=skewness_ht;
    # mout(ridx,16)=kurtosis_ht;

    no_of_pixels = 0  # clear
    phase = 0  # clear

json_params = json.dumps(parameters, sort_keys=True)

import pprint

pp = pprint.PrettyPrinter(indent=4)
project_info = json.loads(json_params)
pp.pprint(project_info)

# print json_params


mask = mask * 255.
cv2.imshow("Masked", mask)
cv2.waitKey(0)


# Some values
# std dev - 0.03  -  0.06
# volu 4.4 - 11.2
# area projected 3.5  -  6.2 e-11
