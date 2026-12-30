# Cultivar classification

Install scikit-learn, pandas, numpy and matplotlib. The public [wine benchmark](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) is built into sklearn. A stratified split and five folds separate selection from testing. Check predictions.csv against results.txt. The single error in 36 test cases is not a field reliability guarantee.

## Reproduce

From the extracted directory, use Python 3.12 for Python examples.

`python run.py`

![Example output](classes.png)