"""Classify the three cultivar labels. Hold out one fifth before fitting."""
import numpy as np, pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,ConfusionMatrixDisplay,accuracy_score
import matplotlib.pyplot as plt
x,y=load_wine(return_X_y=True,as_frame=True)
assert not x.isna().any().any() and not x.duplicated().any()
a,b,c,d=train_test_split(x,y,test_size=.2,stratify=y,random_state=27)
assert set(a.index).isdisjoint(b.index)
cv=GridSearchCV(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
 {'logisticregression__C':[.01,.1,1,10]},cv=StratifiedKFold(5,shuffle=True,random_state=27),scoring='f1_macro')
cv.fit(a,c)
p=cv.predict(b)
print(x.shape,y.value_counts(),cv.cv_results_['mean_test_score'],cv.best_params_)
print('Baseline',DummyClassifier(strategy='most_frequent').fit(a,c).score(b,d))
print(classification_report(d,p,digits=3))
pd.DataFrame({'actual':d,'prediction':p,'score':cv.predict_proba(b).max(1)}).to_csv('predictions.csv')
fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
for label in range(3):
 g=a[c==label];ax[0].scatter(g.color_intensity,g.flavanoids,label=label,alpha=.78)
ax[0].set(xlabel='Colour intensity',ylabel='Flavanoids',title='Development samples')
ax[0].legend()
ConfusionMatrixDisplay.from_predictions(d,p,ax=ax[1],cmap='Blues',colorbar=False)
ax[1].set_title('Held-out samples')
fig.savefig('classes.png',dpi=160)
