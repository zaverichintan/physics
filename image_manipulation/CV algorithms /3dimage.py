# 3D image plotting

import cv2
# from mayavi import mlab

import matplotlib.pyplot as plt
import numpy as np
# img = cv2.imread('diff_after_thr.png', 0)


img = cv2.imread('images/adv/phasemaps/diff_with_unwrapp-9.png', 0)
img = img / float(255)
img = img / 2

nx, ny = 640, 640
x = range(nx)
y = range(ny)
img_new = np.zeros((640, 640))

print img_new.size
for i in range(0, 480):
    for j in range(0, 640):
        img_new[i, j] = img[i, j]

for i in range(0, 480):
    for j in range(0, 640):
        if (img[i, j] > 0):
            print "yea"

print img_new

hf = plt.figure()
ha = hf.add_subplot(111, projection='3d')

X, Y = np.meshgrid(x, y)
# print X

ha.plot_surface(X, Y, img_new)

plt.show()

# import matplotlib.cm as cmx
#
# cs = 0.5
#
# cm = plt.get_cmap("RdYlGn")
# cNorm = matplotlib.colors.Normalize(vmin=min(cs), vmax=max(cs))
# scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=cm)
# fig = plt.figure()
# ax = Axes3D(fig)
# ax.scatter(X, Y, img_new, c=scalarMap.to_rgba(cs))
# scalarMap.set_array(cs)
# fig.colorbar(scalarMap)
# plt.show()
