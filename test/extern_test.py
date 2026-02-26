import numpy as np
import math
from matplotlib import image

seq_len = 512
dimension = 768
data = np.zeros((seq_len, dimension))

for pos in range(seq_len):
   for i in range(dimension):
      if i % 2 == 0:
          data[pos,i] = math.sin(pos / math.pow(10000, i / dimension))
      else:
          data[pos,i] = math.cos(pos / math.pow(10000, (i-1) / dimension))

image.imsave('Sinusoidal.png', data)
