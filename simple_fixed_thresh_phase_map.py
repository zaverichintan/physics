import cv2
from matplotlib import pyplot as plt
from skimage.restoration import unwrap_phase

globvar_avg = 0


class Annotate(object):
    def __init__(self, diff):
        self.differnce = diff
        self.x0 = None
        self.y0 = None
        self.x1 = None
        self.y1 = None
        self.ax = plt.gca()
        self.ax.figure.canvas.mpl_connect('button_press_event', self.on_press)
        self.ax.figure.canvas.mpl_connect('button_release_event', self.on_release)

    def on_press(self, event):
        print 'press'
        self.x0 = event.xdata
        self.y0 = event.ydata
        # return x0,y0

    def on_release(self, event):
        print 'release'
        x1 = event.xdata
        y1 = event.ydata
        self.calculate(int(self.x0), int(self.y0), int(x1), int(y1))

    def calculate(self, a, b, c, d):
        # print a, b, c, d
        # print self.differnce
        sum = 0
        count = 0
        for i in range(a, c):
            for j in range(b, d):
                sum = sum + self.differnce[i, j]
                count = count + 1
        if (sum == 0):
            if (count == 0):
                print "Try again"
        else:
            global globvar_avg
            globvar_avg = sum / count
            printing()
            # print globvar_avg


image_num = '10'

# reading image
# reading image form url
import numpy as np

# req = urllib.urlopen('http://olbx.in/physics/8.bmp')
# arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
# img = cv2.imdecode(arr,0) # 'load it as it is'


img = cv2.imread('images/adv/' + image_num + '.bmp', 0)
# print "image", img.shape
ref = cv2.imread('images/r2.bmp', 0)
# ref = cv2.imread('images/malaria/positive/r1.bmp', 0)
dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)
# print "dft ", dft.shape

# print "dft shift", dft_shift.shape
# for only FFT output
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

rows, cols = img.shape
crow = 176
ccol = 324
# crow = 308
# ccol = 388

# create a mask first, center square is 1, remaining all zeros
mask = np.zeros((rows, cols, 1), np.uint8)

cv2.circle(mask, (ccol, crow), 30, 1, thickness=-1)

# apply mask and inverse DFT
fshift = dft_shift * mask
f_ishift = np.fft.ifftshift(fshift)
img_back = cv2.idft(f_ishift)
print img_back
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

rows, cols = ref.shape
crow = 176
ccol = 324
# crow = 308
# ccol = 388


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

plt.show()

# from operator import sub

# diff = map(sub, img_phase_var, ref_phase_var)

print "imh phase var", img_phase_var.shape

diff = []
temp = 0
temp1 = 0

diff = np.subtract(ref_phase_var, img_phase_var)  # for first image
# diff = np.subtract(img_phase_var, ref_phase_var)  # for second image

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


avg = np.ma.average(diff, weights=range(307200, 0, -1))
avg = np.average(diff)

for i in range(0, len(diff)):
    for j in range(0, len(diff[0])):
        if (diff[i][j] < 1.8):  # avg = 0.82
            diff[i][j] = 0

    # print(diff)
    # saveimage()
    res = np.float32(diff)
    scaling_factor = np.float32(255 / 6.28)
    res = res * scaling_factor

    cv2.imwrite("diff_after_thr.png", res)
    # cv2.imwrite('images/adv/phasemaps/diff_with_unwrapp-' + image_num + '.png', res)

print diff.shape

plt.plot(diff)

plt.subplot(111), plt.imshow(diff)
plt.pcolormesh(diff)
plt.colorbar()
plt.title('Phase Difference'), plt.xticks([]), plt.yticks([])
plt.show()
