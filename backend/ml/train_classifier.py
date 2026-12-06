import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import Food101, ImageFolder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from backend.ml.vision import model_for, transform
from backend.app.config import MODEL_DIR, DATA_DIR

def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', choices=['food101','folder'], default='food101'); p.add_argument('--data', type=Path, default=DATA_DIR); p.add_argument('--download', action='store_true'); p.add_argument('--epochs', type=int, default=5); p.add_argument('--batch',type=int,default=32); p.add_argument('--workers',type=int,default=0); p.add_argument('--output',type=Path,default=MODEL_DIR/'classifier.pt'); p.add_argument('--no-pretrained',action='store_true'); p.add_argument('--mlflow',action='store_true'); args=p.parse_args()
    if args.epochs < 1: p.error('epochs must be positive')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if args.dataset=='food101':
        train_full=Food101(args.data,split='train',transform=transform(True),download=args.download)
        val_full=Food101(args.data,split='train',transform=transform(),download=False)
        test=Food101(args.data,split='test',transform=transform(),download=False)
        indices=np.random.default_rng(42).permutation(len(train_full)); cut=int(len(indices)*.9)
        train=Subset(train_full,indices[:cut]); val=Subset(val_full,indices[cut:]); classes=train_full.classes
    else:
        train=ImageFolder(args.data/'train',transform=transform(True)); val=ImageFolder(args.data/'val',transform=transform()); test=ImageFolder(args.data/'test',transform=transform()); classes=train.classes
        if not (classes==val.classes==test.classes): raise ValueError('train/val/test must have identical class folder names')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device,flush=True)
    loaders=[DataLoader(x,batch_size=args.batch,shuffle=i==0,num_workers=args.workers) for i,x in enumerate((train,val,test))]
    model=model_for(classes,not args.no_pretrained).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4); loss_fn=nn.CrossEntropyLoss()
    def evaluate(loader):
        model.eval(); ys=[]; preds=[]
        with torch.inference_mode():
            for x,y in loader:
                preds.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
        return {'accuracy':float(accuracy_score(ys,preds)), 'macro_f1':float(f1_score(ys,preds,average='macro',zero_division=0))},ys,preds
    args.output.parent.mkdir(parents=True,exist_ok=True); best=-1.; history=[]
    for epoch in range(args.epochs):
        model.train(); loss_sum=0.; count=0
        for x,y in loaders[0]:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); optimizer.step(); loss_sum+=loss.item()*len(y); count+=len(y)
        metrics,_,_=evaluate(loaders[1]); row={'epoch':epoch+1,'train_loss':loss_sum/count,**metrics}; history.append(row); print(row,flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1']; torch.save({'classes':classes,'state_dict':model.state_dict()},args.output)
    model.load_state_dict(torch.load(args.output,map_location=device,weights_only=True)['state_dict']); metrics,ys,preds=evaluate(loaders[2]); result={'validation_history':history,'test':metrics,'test_classification_report':classification_report(ys,preds,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)}
    report=args.output.with_suffix('.metrics.json'); report.write_text(json.dumps(result,indent=2)); print('Held-out test:',metrics)
    if args.mlflow:
        import mlflow
        mlflow.set_experiment('food-lens-classification')
        with mlflow.start_run():
            mlflow.log_params({'dataset':args.dataset,'epochs':args.epochs,'batch':args.batch,'architecture':'efficientnet_b0','seed':42})
            for row in history: mlflow.log_metrics({k:v for k,v in row.items() if k!='epoch'},step=row['epoch'])
            mlflow.log_metrics({f'test_{k}':v for k,v in metrics.items()}); mlflow.log_artifact(str(report)); mlflow.log_artifact(str(args.output))

if __name__=='__main__': main()
