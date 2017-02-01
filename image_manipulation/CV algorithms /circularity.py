import cv2

raw_image = cv2.imread('diff_with_unwrapp.png')

# raw_image = cv2.imread('rawImage.jpg')
# cv2.imshow('Original Image', raw_image)
# cv2.waitKey(0)

bilateral_filtered_image = cv2.bilateralFilter(raw_image, 5, 115, 115)
# cv2.imshow('Bilateral', bilateral_filtered_image)
# cv2.waitKey(0)

edge_detected_image = cv2.Canny(bilateral_filtered_image, 5, 20)
cv2.imshow('Edge', edge_detected_image)
cv2.waitKey(0)

contours, hierarchy = cv2.findContours(edge_detected_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

counter = 0

contour_list = []
for contour in contours:

    approx = cv2.approxPolyDP(contour,0.02*cv2.arcLength(contour,True),True)

    area = cv2.contourArea(contour)
    counter = counter + 1
    if(area>5):
        contour_list.append(contour)
    # if ((len(approx) > 8) & (len(approx) < 555) & (area > 30) ):
    #     contour_list.append(contour)

cv2.drawContours(raw_image, contour_list,  -1, (255,255,0), 1)
cv2.imshow('Objects Detected',raw_image)
cv2.waitKey(0)

print counter