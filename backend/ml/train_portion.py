import argparse, json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from backend.app.config import MODEL_DIR

FEATURES=['label','area_fraction','plate_diameter_cm']
def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True,type=Path); p.add_argument('--output',type=Path,default=MODEL_DIR/'portion.joblib'); args=p.parse_args()
    df=pd.read_csv(args.csv).dropna(subset=FEATURES+['grams','meal_id']).copy()
    df['label']=df.label.str.strip().str.lower().str.replace(r'[\s-]+','_',regex=True)
    if len(df)<30 or df.meal_id.nunique()<5: raise ValueError('Provide at least 30 measured portions across at least 5 distinct meals')
    if not (df.area_fraction.between(0,1,inclusive='right').all() and df.plate_diameter_cm.between(10,50).all() and df.grams.between(1,2000).all()): raise ValueError('Invalid measurement range')
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(df,groups=df.meal_id))
    preprocessing=ColumnTransformer([('class',OneHotEncoder(handle_unknown='ignore'),['label']),('numeric','passthrough',['area_fraction','plate_diameter_cm'])])
    model=Pipeline([('features',preprocessing),('model',RandomForestRegressor(n_estimators=200,min_samples_leaf=2,random_state=42,n_jobs=-1))]); model.fit(df.iloc[train][FEATURES],df.iloc[train].grams); pred=model.predict(df.iloc[test][FEATURES]); y=df.iloc[test].grams
    metrics={'mae_g':float(mean_absolute_error(y,pred)),'rmse_g':float(mean_squared_error(y,pred)**.5),'r2':float(r2_score(y,pred)),'test_rows':len(test)}; args.output.parent.mkdir(parents=True,exist_ok=True); joblib.dump({'model':model,'labels':sorted(df.iloc[train].label.unique().tolist())},args.output); args.output.with_suffix('.metrics.json').write_text(json.dumps(metrics,indent=2)); print(metrics)

if __name__=='__main__': main()
