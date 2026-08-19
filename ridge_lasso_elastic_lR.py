import pandas as pd 
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("/Users/nomanmacbook/Downloads/Ridge Lassso Elastic Regression Practicals/Algerian_forest_fires_dataset_UPDATE.csv",header=1)
# print(df.head())
# print(df.columns)
# df.isnull().sum() 
# print(df.isnull().sum())
df.isnull().any(axis=1) 
print(df.isnull().any(axis=1))
print(df.isnull().any(axis=1))
print(df[df.isnull().any(axis=1)])
#The dataset is converted into two sets based on Region from 122th index, we can make a new column based on the Region
#1 : "Bejaia Region Dataset"
#2 : "Sidi-Bel Abbes Region Dataset"
#Add new column with region

df.loc[:122,"Region"]=0
df.loc[122:,"Region"]=1
# print(df)
# print(df.info())

df[["Region"]]=df[["Region"]].astype(int)
#print(df.info())
#print(df.isnull().sum())
df=df.dropna().reset_index(drop=True)
#print(df.isnull().sum())

#print(df.iloc[[122]])
df.columns=df.columns.str.strip()
#print(df.info())
df=df.drop(122).reset_index(drop=True)
df[['month','day','year','Temperature','RH','Ws']]=df[['month','day','year','Temperature','RH','Ws']].astype(int)#print(df.info())
#print(df.info())
#print(df.iloc[[121]])
#'O' ka matlab Object hai.
object=[feature for feature in df.columns if df[feature].dtypes=="O"]

for i in object:
    if i!="Classes":
        df[i]=df[i].astype(float)
# print(df.info())
# print(df.describe())

#df.to_csv("Algerian_forest_fires_cleaned.csv", index=False)
df_copy=df.drop(['day','month','year'],axis=1)
print(df_copy.head())

df_copy["Classes"]=np.where(df_copy["Classes"].str.contains("not fire"),0,1)
#categories in classes 
print(df_copy["Classes"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

'''
classlabels=["Fire","Not Fire"]
plt.figure(figsize=(12,7))
plt.pie(percentage,labels=classlabels,autopct='%1.1f%%')
plt.title("Pie Chart of Classes")
plt.show()
'''
df_=pd.read_csv("Algerian_forest_fires_cleaned.csv")
df_.drop(["day","month","year"],axis=1,inplace=True)

df_["Classes"]=np.where(df_["Classes"].str.contains("not fire"),0,1)
print(df_.head())
#print(df_["Classes"].value_counts())
print(df_.corr())
'''
plt.figure(figsize=(14, 10))
sns.heatmap(df_.corr(),annot=True, fmt='.2f',cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
'''

X=df_.drop("FWI",axis=1)
Y=df_["FWI"]
print(X.head())
print(Y.head())

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)
print(X_train.shape)
print(X_test.shape)
# print(y_train.shape)
# print(y_test.shape)
# plt.figure(figsize=(14, 10))
# sns.heatmap(X_train.corr(),annot=True, fmt='.2f',cmap='coolwarm')
# plt.title('Correlation Heatmap')
#plt.show()

def correlation(dataset, threshold):
    col_corr = set()
    corr_matrix = dataset.corr()

    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                colname = corr_matrix.columns[i]
                col_corr.add(colname)

    return col_corr

remove_corr=correlation(X_train,0.85)
print(remove_corr)

X_train.drop(remove_corr,axis=1,inplace=True)
X_test.drop(remove_corr,axis=1,inplace=True)
# print(X_train.shape)
# print(X_test.shape)

from sklearn.preprocessing import StandardScaler

scalar=StandardScaler()
X_train_scalr=scalar.fit_transform(X_train)
X_test_scalr=scalar.transform(X_test)
#print(X_train_scalr)

# plt.figure(figsize=(10, 5))

# plt.subplot(1, 2, 1)
# plt.boxplot(X_train)
# plt.title("Before Scaling")

# plt.subplot(1, 2, 2)
# plt.boxplot(X_train_scalr)
# plt.title("After Scaling")

# plt.tight_layout()
#plt.show()

##linear regression MOdel training 
'''
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error 
from sklearn.metrics import r2_score
linreg=LinearRegression()
linreg.fit(X_train_scalr,y_train)
y_pred=linreg.predict(X_test_scalr)
# print("X_train:", X_train.shape)
# print("X_test:", X_test.shape)
# print("y_train:", y_train.shape)
# print("y_test:", y_test.shape)
# print("y_pred:", y_pred.shape)
mae=mean_absolute_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print(f"linear regression mean_absolute_error {mae}")
print(f"linear regressuion r2_score {r2}")
plt.scatter(y_test,y_pred)
plt.show()
'''
#lasso regression 
'''
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error 
from sklearn.metrics import r2_score
lassoreg=Lasso()
lassoreg.fit(X_train_scalr,y_train)
y_preds=lassoreg.predict(X_test_scalr)

mae=mean_absolute_error(y_test,y_preds)
r2=r2_score(y_test,y_preds)
print(f"lasso regression mean_absolute_error {mae}")
print(f"lasso  regressuion r2_score {r2}")
plt.scatter(y_test,y_preds)
'''
#Ridge Regession
'''
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error 
from sklearn.metrics import r2_score
Ridgereg=Ridge()
Ridgereg.fit(X_train_scalr,y_train)
y_pred=Ridgereg.predict(X_test_scalr)

mae=mean_absolute_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print(f"Ridge regression mean_absolute_error {mae}")
print(f"ridge  regressuion r2_score {r2}")
plt.scatter(y_test,y_pred)
'''
#ElasticNet
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error 
from sklearn.metrics import r2_score
ElasticNetreg=ElasticNet()
ElasticNetreg.fit(X_train_scalr,y_train)
y_pred=ElasticNetreg.predict(X_test_scalr)

mae=mean_absolute_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print(f"ElasticNet regression mean_absolute_error {mae}")
print(f"ElasticNetreg  regressuion r2_score {r2}")
plt.scatter(y_test,y_pred)






