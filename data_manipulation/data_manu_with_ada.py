import numpy as np
import pandas
from sklearn import cross_validation
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier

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

features_train, features_test, labels_train, labels_test = cross_validation.train_test_split(data_in, data_out,
                                                                                             test_size=0.4,
                                                                                             random_state=4)
# clf = RandomForestClassifier(n_estimators=100, min_samples_split=2)
#
# clf.fit(features_train, labels_train)
#
#
#
# pred = clf.predict(features_test)
#
# print(clf.feature_importances_)
#
#
# # probob = clf.predict_proba(features_test)
# # print probob
#
# # tree.export_graphviz(clf, out_file='tree.dot', feature_names=['volume', 'mean_thick', 'max_thick', 'std_thick', 'dia', 'CSA', 'SA', 'Sph'])
#
# # tree.export_graphviz(clf, out_file='tree.dot',
# #                      feature_names=['threshold', 'volume', 'mean_thick', 'max_thick', 'std_thick', 'CV thick', 'PA',
# #                                     'PA/vol', 'dia', 'CSA', 'SA', 'Sph', 'skew', 'Kurt', 'Ar1', 'Sph_with_ri',
# #                                     'SA/vol'])
# # predin = clf.predict(data_new_pred)
# # print predin
#
# acc = accuracy_score(pred, labels_test)
# print "Accuracy is - "
# print acc
#########################################################
bdt = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                         algorithm="SAMME",
                         n_estimators=200)

bdt.fit(features_train, labels_train)

pred = bdt.predict(features_test)

acc = accuracy_score(pred, labels_test)
print "Accuracy is - "
print acc

# load iris the datasets

knn = KNeighborsRegressor(n_neighbors=5)
# Fit the model on the training data.
knn.fit(features_train, labels_train)
# Make point predictions on the test set using the fit model.
predictions = knn.predict(features_test)

# Get the actual values for the test set.
actual = labels_test

# Compute the mean squared error of our predictions.
mse = (((predictions - actual) ** 2).sum()) / len(predictions)

print "MSE is - "
print mse

from matplotlib.colors import ListedColormap

n_neighbors = 15

from matplotlib import pyplot as plt
from sklearn import neighbors

h = .02  # step size in the mesh

# Create color maps
cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

for weights in ['uniform', 'distance']:
    # we create an instance of Neighbours Classifier and fit the data.
    clf = neighbors.KNeighborsClassifier(n_neighbors, weights=weights)
    clf.fit(features_train, labels_test)

    # Plot the decision boundary. For that, we will assign a color to each
    # point in the mesh [x_min, x_max]x[y_min, y_max].
    x_min, x_max = features_train.min() - 1, features_train.max() + 1
    y_min, y_max = labels_train.min() - 1, labels_train.max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])

    # Put the result into a color plot
    Z = Z.reshape(xx.shape)
    plt.figure()
    plt.pcolormesh(xx, yy, Z, cmap=cmap_light)

    # Plot also the training points
    plt.scatter(features_train, labels_train, c=labels_test, cmap=cmap_bold)
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title("3-Class classification (k = %i, weights = '%s')"
              % (n_neighbors, weights))

plt.show()
