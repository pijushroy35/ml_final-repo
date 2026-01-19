import numpy as np
import pandas as pd
import pickle
import sklearn


from sklearn. model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    RocCurveDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

df=pd.read_csv('/Users/macbookpro/Downloads/ml_final_exam/train.csv')

X=df.drop('price_range',axis=1)
y=df['price_range']

numeric_columns=X.select_dtypes(include=['int64','float64']).columns
categoric_columns=X.select_dtypes(include=['object','bool']).columns
#print(categoric_columns)
num_pipe = Pipeline(
    steps=[
       ('imputer',SimpleImputer(strategy='median')),
       ('scaler',StandardScaler())
    ]
)
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,
    random_state=42
    )

lgr_pipeline = Pipeline(
    steps = [
        ('preprocessor',num_pipe),
        ('model',LogisticRegression(max_iter=100))
    ]
)

lgr_pipeline.fit(X_train,y_train)
y_pred = lgr_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f'Accuracy: {accuracy}')
print(f'Precision: {precision}')
print(f'Recall: {recall}')
print(f'F1 Score: {f1}')

with open('lgr_model.pkl', 'wb') as file:
    pickle.dump(lgr_pipeline, file)

