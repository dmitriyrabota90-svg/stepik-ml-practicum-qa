import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score, confusion_matrix, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FILES = {
    "bank": ("Bank_Customer_Churn_Prediction.csv", "churn", "customer_id"),
    "rent": ("House_Rent_Dataset.csv", "Rent", "row_id"),
    "fraud": ("creditcard.csv", "Class", "row_id"),
    "titanic": ("train.csv", "Survived", "PassengerId"),
    "telco": ("train.csv", "Churn", "customerID"),
    "stroke": ("healthcare-dataset-stroke-data.csv", "stroke", "id"),
}
METRIC = {"rent":"mae", "titanic":"accuracy"}

def describe(d, target):
    y=d[target]
    return {"shape":list(d.shape), "types":d.dtypes.astype(str).to_dict(),
            "missing":d.isna().sum().to_dict(), "duplicate_rows":int(d.duplicated().sum()),
            "target":y.describe().to_dict() if target=="Rent" else y.value_counts().to_dict()}

def features(d, project, target, key):
    x=d.drop(columns=[target,key], errors="ignore").copy()
    if project=="rent":
        x=x.drop(columns=["Posted On", "Point of Contact"])
        n=x.pop("Floor").str.extract(r"^\s*(-?\d+|(?:Upper |Lower )?Basement|Ground)\s*out of\s*(\d+)", flags=2)
        x["floor_number"]=pd.to_numeric(n[0].str.lower().map(lambda z: {"ground":"0","upper basement":"-1","lower basement":"-2","basement":"-1"}.get(z,z)),errors="coerce")
        x["building_floors"]=pd.to_numeric(n[1],errors="coerce")
        x["floor_fraction"]=x.floor_number/x.building_floors.where(x.building_floors>0)
    elif project=="titanic":
        x["title"]=x.pop("Name").str.extract(r",\s*([^.]*)\.")[0]
        x=x.drop(columns=["Cabin","Ticket"])
        x["family_size"]=1+x["Parch"]+x["SibSp"]
    elif project=="telco":
        x["TotalCharges"]=pd.to_numeric(x["TotalCharges"],errors="coerce")
    return x

def get_candidates(x, project):
    cat=[c for c in x if not pd.api.types.is_numeric_dtype(x[c])]
    num=[c for c in x if c not in cat]
    prep=ColumnTransformer([
        ("num",Pipeline([("fill",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),num),
        ("cat",Pipeline([("fill",SimpleImputer(strategy="constant",fill_value="__MISSING__")),("ohe",OneHotEncoder(handle_unknown="ignore",min_frequency=3))]),cat),
    ])
    if project=="rent":
        models={"dummy":DummyRegressor(strategy="median"),"ridge":Ridge(alpha=8),"random_forest":RandomForestRegressor(n_estimators=100,min_samples_leaf=4,n_jobs=3,random_state=SEED)}
    else:
        models={"dummy":DummyClassifier(strategy="prior"),"logistic":LogisticRegression(max_iter=700),"random_forest":RandomForestClassifier(n_estimators=90 if project!="fraud" else 45,min_samples_leaf=4,n_jobs=3,random_state=SEED)}
    return {name:Pipeline([("prepare",prep),("model",m)]) for name,m in models.items()}

def score_prob(m,x):
    classes=list(m.named_steps["model"].classes_)
    assert 1 in classes, classes
    return m.predict_proba(x)[:,classes.index(1)]

def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=float)+"\n", encoding="utf-8")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("project", choices=FILES)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output",type=Path, default=Path("results"))
    a=ap.parse_args()
    name,target,key=FILES[a.project]
    d=pd.read_csv(a.data/name)
    overview=describe(d,target)
    if key=="row_id": d=d.assign(row_id=np.arange(len(d)))
    assert d[key].is_unique and d[key].notna().all()
    y=d[target].map({"No":0,"Yes":1}) if a.project=="telco" else d[target]
    assert y.notna().all()
    x=features(d,a.project,target,key)
    if a.project=="rent":
        dates=pd.to_datetime(d["Posted On"],errors="raise")
        cutoff=dates.sort_values().iloc[int(.8*len(d))]
        tr=d.index[dates.lt(cutoff)].to_numpy(); va=d.index[dates.ge(cutoff)].to_numpy()
        protocol=f"Time split at {cutoff.date()}, dates excluded from features"
    elif a.project=="fraud":
        time=d["Time"]
        cutoff=time.sort_values().iloc[int(.8*len(d))]
        tr=d.index[time.lt(cutoff)].to_numpy(); va=d.index[time.ge(cutoff)].to_numpy()
        protocol=f"Chronological split by recorded Time at {cutoff}; label availability unknown"
    elif a.project=="titanic":
        tr,va=next(GroupShuffleSplit(test_size=.22,n_splits=1,random_state=SEED).split(x,y,d.Ticket))
        assert not set(d.Ticket.iloc[tr]) & set(d.Ticket.iloc[va])
        protocol="Ticket groups held together (group split); different ticket groups can contain relatives"
    else:
        tr,va=train_test_split(np.arange(len(d)),test_size=.25,random_state=SEED,stratify=y)
        protocol="Seeded stratified split; no overlap by technical ID"
    assert len(np.intersect1d(tr,va))==0 and len(tr)+len(va)==len(d)
    models=get_candidates(x.iloc[tr],a.project)
    scores={}; preds={}
    for k,m in models.items():
        m.fit(x.iloc[tr],y.iloc[tr])
        if a.project=="rent":
            p=np.maximum(0,m.predict(x.iloc[va])); preds[k]=p
            scores[k]={"mae":mean_absolute_error(y.iloc[va],p),"rmse":root_mean_squared_error(y.iloc[va],p)}
        else:
            p=score_prob(m,x.iloc[va]); preds[k]=p
            scores[k]={"ap":average_precision_score(y.iloc[va],p),"roc_auc":roc_auc_score(y.iloc[va],p),"accuracy":accuracy_score(y.iloc[va],p>=.5),
                       "confusion_threshold_0.5":confusion_matrix(y.iloc[va],p>=.5,labels=[0,1]).tolist()}
    measure=METRIC.get(a.project,"ap")
    best=(min if measure=="mae" else max)([k for k in models if k!="dummy"],key=lambda k:scores[k][measure])
    p=preds[best]
    a.output.mkdir(parents=True,exist_ok=True)
    out=a.output
    ids=d[key].iloc[va].astype(str)
    dump(out/"metrics.json",{"eda":overview,"train_n":int(len(tr)),"validation_n":int(len(va)),"validation_target":y.iloc[va].describe().to_dict(),"protocol":protocol,"metrics":scores,"selected":best,"selection_metric":measure,
          "features":list(x.columns),"limits":"Validation is used to choose candidates: no independent generalization or leaderboard result is claimed."})
    if a.project not in {"titanic","telco"}: dump(out/"validation_ids.json",ids.tolist())
    if a.project=="bank":
        r=pd.DataFrame({key:ids.to_numpy(),"churn_probability":p}).sort_values(["churn_probability",key],ascending=[False,True])
        r[[key,"churn_probability" if a.project=="bank" else "fraud_probability"]].rename(columns={key:"row_id","churn_probability":"prediction","fraud_probability":"prediction"}).to_csv(out/"validation_predictions.csv",index=False)
        r.head(5).to_csv(out/"high_risk_clients.csv",index=False)
    elif a.project=="rent":
        r=d.iloc[va][[key,target]].assign(predicted_Rent=p,absolute_error=np.abs(y.iloc[va].to_numpy()-p))
        r.to_csv(out/"rent_predictions.csv",index=False)
        (r.join(d[["City"]]).groupby("City").absolute_error.agg(["size","mean","median"]).to_csv(out/"error_by_city.csv"))
    elif a.project=="fraud":
        r=d.iloc[va][[key,"Time","Amount","Class"]].assign(fraud_probability=p,predicted_class=(p>=.5).astype(int)).sort_values(["fraud_probability",key],ascending=[False,True])
        r[[key,"churn_probability" if a.project=="bank" else "fraud_probability"]].rename(columns={key:"row_id","churn_probability":"prediction","fraud_probability":"prediction"}).to_csv(out/"validation_predictions.csv",index=False)
        r.head(10).to_csv(out/"suspicious_transactions.csv",index=False)
    elif a.project=="stroke":
        r=d.iloc[va][[key,"age","bmi",target]].assign(stroke_probability=p,predicted_class=(p>=.5).astype(int))
        r.to_csv(out/"patient_predictions.csv",index=False)
    else:
        test=pd.read_csv(a.data/"test.csv").set_index(key,drop=False)
        template=pd.read_csv(a.data/("gender_submission.csv" if a.project=="titanic" else "sample_submission.csv"))
        assert test.index.is_unique and template[key].is_unique and set(test.index)==set(template[key])
        chosen=models[best].fit(x,y)
        q=score_prob(chosen,features(test.loc[template[key]],a.project,target,key))
        assert np.all(np.isfinite(q)) and np.all((q>=0)&(q<=1))
        label=target if a.project=="titanic" else "Churn_probability"
        pd.DataFrame({key:template[key],label:(q>=.5).astype(int) if a.project=="titanic" else q}).to_csv(out/"submission.csv",index=False)
    print(a.project,best,measure,round(scores[best][measure],5), "baseline",round(scores["dummy"][measure],5))

if __name__=="__main__":
    main()
