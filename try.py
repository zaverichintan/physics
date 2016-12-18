import urllib

import cv2
import numpy as np
from matplotlib import pyplot as plt

req = urllib.urlopen('http://olbx.in/physics/8.bmp')
arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
img = cv2.imdecode(arr, 0)  # 'load it as it is'

# img = cv2.imread('images/adv/8.bmp', 0)
#
print img
img = img / float(255)
plt.plot(img)
plt.subplot(111), plt.imshow(img)
plt.pcolormesh(img)
plt.colorbar()
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()
