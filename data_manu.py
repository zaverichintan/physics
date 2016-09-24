import numpy as np
import pandas

data = pandas.read_csv('data/mixed_data_final.csv', sep=',', header=None, dtype={'a': np.float64},
                       float_precision='high',
                       names=['serial', 'threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick', 'PA',
                              'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri', 'SA/vol',
                              'output'])

print data['threshold']
