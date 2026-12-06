from threading import RLock
from .config import MODEL_DIR

class Inference:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.lock = RLock()
        self.classifier = self.detector = self.portion_model = self.freshness = None

    def status(self):
        return {k: (self.model_dir / v).is_file() for k,v in {'classifier':'classifier.pt','detector':'detector.pt','portion':'portion.joblib','freshness':'freshness.pt'}.items()}

    def classify(self, image, freshness=False):
        import torch
        from backend.ml.vision import load_classifier, transform
        attr = 'freshness' if freshness else 'classifier'
        with self.lock:
            cached = getattr(self, attr)
            if cached is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                model, classes = load_classifier(self.model_dir / f'{attr}.pt', device)
                cached = (model, classes, device)
                setattr(self, attr, cached)
            model, classes, device = cached
            with torch.inference_mode():
                probabilities = model(transform()(image).unsqueeze(0).to(device)).softmax(1)[0]
                scores, indices = probabilities.topk(min(3, len(classes)))
            return [{'label': classes[i], 'confidence': round(float(s), 4)} for s,i in zip(scores.tolist(), indices.tolist())]

    def detect(self, image):
        from ultralytics import YOLO
        with self.lock:
            if self.detector is None:
                self.detector = YOLO(str(self.model_dir / 'detector.pt'))
            result = self.detector.predict(image, conf=0.30, verbose=False, max_det=20)[0]
            items = []
            width, height = image.size
            for i, box in enumerate(result.boxes):
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                polygon = None
                area = None
                if result.masks is not None:
                    import numpy as np
                    points = result.masks.xyn[i]
                    if len(points) >= 3:
                        polygon = points.tolist()
                        x,y = points[:,0],points[:,1]
                        area = float(abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))/2)
                items.append({'label':result.names[int(box.cls.item())], 'confidence':round(float(box.conf.item()),4), 'box':[x1/width,y1/height,x2/width,y2/height], 'polygon':polygon, 'area_fraction':area})
            return items

    def predict_grams(self, label, area, diameter):
        if area is None or diameter is None or not self.status()['portion']:
            return None
        import joblib
        from backend.ml.portion import portion_features
        with self.lock:
            if self.portion_model is None:
                self.portion_model = joblib.load(self.model_dir / 'portion.joblib')
            model = self.portion_model['model']
            if label not in self.portion_model['labels']:
                return None
            pred = float(model.predict(portion_features(label, area, diameter))[0])
            return round(max(1, min(2000, pred)), 1)
