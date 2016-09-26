import numpy as np
import pandas
from sklearn import cross_validation

data = pandas.read_csv('data/mixed_data_final.csv', sep=',', header=None, dtype={'a': np.float64},
                       float_precision='high',
                       names=['serial', 'threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick', 'PA',
                              'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri', 'SA/vol',
                              'output'])

data_in = pandas.read_csv('data/mixed_data_final_input.csv', sep=',', header=None, dtype={'a': np.float64},
                          float_precision='high',
                          names=['serial', 'threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick',
                                 'PA',
                                 'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri', 'SA/vol'])
data_out = pandas.read_csv('data/mixed_data_final_output.csv', sep=',', header=None)

data_new_pred = pandas.read_csv('data/data_new_pred.csv', sep=',', header=None)

# print "%.25f" %data['volume'][0]
# print data.describe()
# data = shuffle(data)
# print data["output"]
# print data_in.describe()
# print data_out.describe()
# print data_new_pred.describe()

features_train, features_test, labels_train, labels_test = cross_validation.train_test_split(data_in, data_out,
                                                                                             test_size=0.4,
                                                                                             random_state=4)
# print features_test
# print features_train




from sklearn import tree
from sklearn.metrics import accuracy_score

clf = tree.DecisionTreeClassifier(min_samples_split=40)

clf.fit(features_train, labels_train)
pred = clf.predict(features_test)
pred_IN = clf.predict(data_new_pred)
print pred_IN

acc = accuracy_score(pred, labels_test)
print "Accuracy is - "
print acc
#########################################################
