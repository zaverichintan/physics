import numpy as np
import pandas
from sklearn import cross_validation
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

data_in = pandas.read_csv('data/mixed_data_final_input.csv', sep=',', header=None, dtype={'a': np.float64},
                          float_precision='high',
                          names=['threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick',
                                 'PA',
                                 'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri', 'SA/vol'])
data_out = pandas.read_csv('data/mixed_data_final_output.csv', sep=',', header=None)

data_new_pred = pandas.read_csv('data/data_new_pred.csv', sep=',', header=None, dtype={'a': np.float64},
                                float_precision='high',
                                names=['threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick',
                                       'PA',
                                       'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri',
                                       'SA/vol'])
print data_in

# a = data_in["volume"]
# print a
# removed line 367

# data_in.drop('PA', axis=1, inplace=True)
# data_in.drop('PA/vol', axis=1, inplace=True)
# data_in.drop('skew', axis=1, inplace=True)
# data_in.drop('Kurt', axis=1, inplace=True)
# data_in.drop('CV thick', axis=1, inplace=True)
# data_in.drop('threshold', axis=1, inplace=True)
# data_in.drop('Ar1', axis=1, inplace=True)
# data_in.drop('Sph_with_ri', axis=1, inplace=True)
# data_in.drop('SA/vol', axis=1, inplace=True)

# print "%.25f" %data['volume'][0]
# print data.describe()
# data = shuffle(data)
# print data["output"]
# print data_in.describe()
# print data_out.describe()
# print data_new_pred.describe()
# print data_out

#
# plt.figure(1)
#
# # linear
# plt.subplot(111)
# plt.title('Volume')
# plt.hist(data_in["CV thick"])
# # plt.bar(data_in["volume"], 445)
# # plt.grid(True)
# y = data_in["CV thick"]
# N = len(y)
# x = range(N)
# width = 1 / 60
# # plt.bar(x, y, width, color="blue")
# # print x
# plt.show()
# plt.subplot(332)
# plt.title('mean_thick')
# plt.hist(data_in["mean_thick"])
# plt.grid(True)
#
# plt.subplot(333)
# plt.title('CV thick')
# plt.hist(data_in["CV thick"])
# plt.grid(True)
#
# plt.subplot(334)
# plt.title('PA')
# plt.hist(data_in["PA"])
# plt.grid(True)
#
# plt.subplot(335)
# plt.title('PA/vol')
# plt.hist(data_in["PA/vol"])
# plt.grid(True)
#
# plt.subplot(336)
# plt.title('dia')
# plt.hist(data_in["dia"])
# plt.grid(True)
#
# plt.subplot(337)
# plt.title('CSA')
# plt.hist(data_in["CSA"])
# plt.grid(True)
#
# plt.subplot(338)
# plt.title('SA')
# plt.hist(data_in["SA"])
# plt.grid(True)
#
# plt.subplot(339)
# plt.title('Sph')
# plt.hist(data_in["Sph"])
# plt.grid(True)
#
#

#
# # Show the plot.
# plt.show()
#
# scatter_matrix(data_in)
# plt.show()
#
features_train, features_test, labels_train, labels_test = cross_validation.train_test_split(data_in, data_out,
                                                                                             test_size=0.4,
                                                                                             random_state=4)
# print features_test
# print features_train
# features_test.to_csv('tiral.csv')
# data_new_pred.to_csv('tiral2.csv')

# clf = tree.DecisionTreeClassifier(min_samples_split=150)
clf = RandomForestClassifier(n_estimators=100, min_samples_split=2)

clf.fit(features_train, labels_train)
pred = clf.predict(features_test)

print(clf.feature_importances_)

# probob = clf.predict_proba(features_test)
# print probob

# tree.export_graphviz(clf, out_file='tree.dot', feature_names=['volume', 'mean_thick', 'max_thick', 'std_thick', 'dia', 'CSA', 'SA', 'Sph'])

# tree.export_graphviz(clf, out_file='tree.dot',
#                      feature_names=['threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick', 'PA',
#                                     'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri',
#                                     'SA/vol'])
# predin = clf.predict(data_new_pred)
# print predin

acc = accuracy_score(pred, labels_test)
print "Accuracy is - "
print acc
#########################################################
