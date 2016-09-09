import numpy as np
from skimage.restoration import unwrap_phase

a = [0,1,2,3,0,1,2,3]
a = np.unwrap(a)
print a