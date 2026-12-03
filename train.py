import sys,joblib,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_predict,cross_val_score
from sklearn.metrics import *
df=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv");y=(df.Churn=="Yes").astype(int)
num=["tenure","MonthlyCharges"];cat=["Contract","InternetService","PaymentMethod","OnlineSecurity","TechSupport","PaperlessBilling"]
X=df[num+cat]
Xa,Xt,ya,yt=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
p=Pipeline([("prep",ColumnTransformer([("num",StandardScaler(),num),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])),("model",LogisticRegression(max_iter=1000,class_weight="balanced"))])
cv=StratifiedKFold(5,shuffle=True,random_state=0)
print("cv auc",cross_val_score(p,Xa,ya,cv=cv,scoring="roc_auc").mean())
p.fit(Xa,ya);q=p.predict_proba(Xt)[:,1];h=q>=0.5
print(len(df),len(yt),"acc",accuracy_score(yt,h),"prec",precision_score(yt,h),"rec",recall_score(yt,h),"f1",f1_score(yt,h),"auc",roc_auc_score(yt,q),"baseline",1-yt.mean())
joblib.dump(p,"churn_pipeline.pkl")
