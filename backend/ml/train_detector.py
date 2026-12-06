import argparse, shutil, json
from pathlib import Path
from backend.app.config import MODEL_DIR

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True,type=Path); p.add_argument('--task',choices=['detect','segment'],default='segment'); p.add_argument('--weights'); p.add_argument('--epochs',type=int,default=50); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default=None); p.add_argument('--batch',type=int,default=8); p.add_argument('--output',type=Path,default=MODEL_DIR/'detector.pt'); p.add_argument('--test',action='store_true'); args=p.parse_args()
    from ultralytics import YOLO
    weights=args.weights or ('yolov8n-seg.pt' if args.task=='segment' else 'yolov8n.pt')
    model=YOLO(weights); model.train(data=str(args.data.resolve()),epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,device=args.device,seed=42,workers=0)
    best=Path(model.trainer.best); args.output.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(best,args.output)
    trained=YOLO(str(args.output)); split='test' if args.test else 'val'; metrics=trained.val(data=str(args.data.resolve()),split=split,device=args.device,workers=0)
    report={k:float(v) for k,v in metrics.results_dict.items()}; args.output.with_suffix('.metrics.json').write_text(json.dumps({'split':split,'metrics':report},indent=2)); print(split,report)

if __name__=='__main__': main()
