from contextlib import asynccontextmanager
from io import BytesIO
from typing import Literal
import warnings
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from .config import ORIGINS, MAX_UPLOAD
from .database import Store
from .nutrition import catalog, FIELDS, key
from .inference import Inference

Image.MAX_IMAGE_PIXELS = 20_000_000

class Item(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    grams: float = Field(gt=0, le=2000)

class MealInput(BaseModel):
    items: list[Item] = Field(min_length=1, max_length=30)
    goal: Literal['similar','higher_protein','lower_calorie'] = 'similar'

async def read_image(file):
    raw = await file.read(MAX_UPLOAD + 1)
    await file.close()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, 'Image exceeds 8 MB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as original:
                if original.format not in {'JPEG','PNG','WEBP'}:
                    raise ValueError('Unsupported image format')
                image = ImageOps.exif_transpose(original).convert('RGB')
                image.thumbnail((1600, 1600))
                return image
    except (UnidentifiedImageError, ValueError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, 'Upload a valid JPG, PNG or WebP image up to 20 megapixels')

def summarize(items, goal):
    result, totals, missing = [], dict.fromkeys(FIELDS, 0.0), []
    for item in items:
        label = key(item.label)
        nutrition = catalog.calculate(label, item.grams)
        food = catalog.get(label)
        if nutrition is None:
            missing.append(label)
        else:
            for field in FIELDS:
                totals[field] += nutrition[field]
        result.append({'label':label, 'name':food['name'] if food else label.replace('_',' ').title(), 'grams':item.grams, 'nutrition':nutrition, 'source':food['source'] if food else None})
    return {'items':result, 'totals':{k:round(v,2) for k,v in totals.items()}, 'missing':missing, 'complete':not missing, 'recommendations':catalog.recommendations([i.label for i in items], goal), 'notice':'Illustrative nutrition values, not laboratory measurements. Review ingredients and weight; recommendations are nutrient-similarity suggestions, not medical advice.'}

def create_app(store=None, inference=None):
    store = store or Store()
    inference = inference or Inference()
    @asynccontextmanager
    async def lifespan(app):
        store.initialize()
        yield
    app = FastAPI(title='Food Lens AI', version='1.0.0', lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=['GET','POST','DELETE'], allow_headers=['Content-Type'])

    @app.get('/api/health')
    def health():
        return {'status':'ok','models':inference.status()}

    @app.get('/api/catalog')
    def foods():
        return sorted(catalog.rows.values(), key=lambda x:x['name'])

    @app.post('/api/analyze')
    async def analyze(file: UploadFile = File(...), plate_diameter_cm: float | None = Form(None, ge=10, le=50)):
        image = await read_image(file)
        status = inference.status()
        if not (status['detector'] or status['classifier']):
            return {'mode':'manual','items':[], 'message':'No trained food model is installed. Select foods manually or train a model using the README.'}
        try:
            detections = await run_in_threadpool(inference.detect, image) if status['detector'] else []
            mode = 'detection'
            if not detections and status['classifier']:
                options = await run_in_threadpool(inference.classify, image)
                detections = [{**options[0], 'alternatives':options[1:]}]
                mode = 'classification'
            for item in detections:
                label = key(item['label'])
                item['label'] = label
                food = catalog.get(label)
                grams = await run_in_threadpool(inference.predict_grams, label, item.get('area_fraction'), plate_diameter_cm)
                item.update(name=food['name'] if food else label.replace('_',' ').title(), grams=grams if grams is not None else (food['serving_g'] if food else None), weight_source='regression estimate' if grams is not None else ('default serving — confirm' if food else 'manual weight required'), catalog_match=food is not None)
            return {'mode':mode,'items':detections,'message':'Review labels and weights. Confidence is model confidence, not nutrition accuracy.' if detections else 'No food detected. Select foods manually.'}
        except Exception as exc:
            import logging
            logging.getLogger(__name__).exception('Inference failed')
            raise HTTPException(503,'Model inference failed. Check model files and ML dependencies on the server.') from exc

    @app.post('/api/freshness')
    async def freshness(file: UploadFile = File(...)):
        image = await read_image(file)
        if not inference.status()['freshness']:
            raise HTTPException(503,'Freshness classifier is not installed')
        try:
            options = await run_in_threadpool(inference.classify, image, True)
            return {'predictions':options, 'notice':'Visual appearance only. Cannot determine whether food is safe to eat.'}
        except Exception as exc:
            raise HTTPException(503,'Freshness inference failed') from exc

    @app.post('/api/nutrition')
    def nutrition(payload: MealInput):
        return summarize(payload.items, payload.goal)

    @app.post('/api/meals', status_code=201)
    def save(payload: MealInput):
        return store.save(summarize(payload.items, payload.goal))

    @app.get('/api/meals')
    def meals(limit: int = Query(20, ge=1, le=100)):
        return store.list(limit)

    @app.delete('/api/meals/{meal_id}', status_code=204)
    def delete(meal_id: int):
        if not store.delete(meal_id):
            raise HTTPException(404,'Meal not found')

    return app

app = create_app()
