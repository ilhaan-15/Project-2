# Extra Credit Report: UCI Iris Dataset

I used the official UCI Iris dataset as my real classification problem for the extra credit.  
The raw data has 150 instances, three classes, and four real-valued features: sepal length, sepal width, petal length, and petal width.  
Because the class label is stored in the last column and written as a species name, I converted the labels to numeric classes and moved the class column to the first position to match the project format.  
All four features are continuous, so I did not need to delete any categorical or Boolean feature columns.  
I z-normalized each feature using the dataset mean and sample standard deviation before running forward selection.  
Using all four normalized features with leave-one-out nearest neighbor gave the baseline accuracy shown in the trace, and forward selection found its best subset at 96.7% accuracy.  
The first feature chosen was feature 3, petal length, which makes sense because Iris setosa is famously separated by petal measurements much more clearly than by sepal measurements.  
The second feature chosen was feature 4, petal width, and together the first two selected features already provide most of the final classification strength.  
The next added features were sepal length and sepal width, but those later additions did not improve the best accuracy beyond the earlier peak.  
This pattern suggests that the petal measurements are the most discriminative dimensions in the Iris data, while the sepal measurements add less unique information once petal structure is already known.  
That interpretation is consistent with the official UCI metadata, which describes the dataset as three Iris species measured by these four flower dimensions.  
For this problem, forward search behaves exactly like the course intuition predicts: it finds a small early subset that captures nearly all of the useful classification signal.

## Best Subset

- Best feature subset: {3,4}
- Feature names: petal length, petal width
- Best leave-one-out accuracy: 96.7%

## References

1. UCI Machine Learning Repository, Iris dataset page: https://archive.ics.uci.edu/dataset/53/iris
2. UCI Iris metadata file used for attribute definitions: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.names
