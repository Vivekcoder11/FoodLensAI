from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
import pytest
from backend.app.main import create_app
from backend.app.database import Store
from backend.app.inference import Inference

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Store(f'sqlite:///{tmp_path / "test.db"}'),Inference(tmp_path))) as c:
        yield c

def image_bytes():
    out=BytesIO(); Image.new('RGB',(64,64),'white').save(out,format='PNG'); return out.getvalue()

def test_catalog_and_health(client):
    assert client.get('/api/health').json()['models']==dict.fromkeys(['classifier','detector','portion','freshness'],False)
    assert len(client.get('/api/catalog').json())>=30

def test_manual_without_model(client):
    r=client.post('/api/analyze',files={'file':('meal.png',image_bytes(),'image/png')}); assert r.status_code==200; assert r.json()['mode']=='manual'; assert r.json()['items']==[]

def test_invalid_upload(client):
    assert client.post('/api/analyze',files={'file':('bad.png',b'bad','image/png')}).status_code==400
    assert client.post('/api/analyze',files={'file':('big.png',b'x'*(8*1024*1024+1),'image/png')}).status_code==413

def test_nutrition_calculation(client):
    r=client.post('/api/nutrition',json={'items':[{'label':'rice','grams':150},{'label':'banana','grams':100}]}); assert r.status_code==200
    data=r.json(); assert data['complete']; assert data['totals']['kcal']==284; assert data['totals']['protein_g']==5.15; assert len(data['recommendations'])==5; assert 'rice' not in [x['id'] for x in data['recommendations']]

def test_unknown_food(client):
    data=client.post('/api/nutrition',json={'items':[{'label':'unknown dish','grams':100}]}).json(); assert not data['complete']; assert data['items'][0]['nutrition'] is None; assert data['missing']==['unknown_dish']

def test_validation(client):
    for payload in [{'items':[]},{'items':[{'label':'rice','grams':-1}]},{'items':[{'label':'rice','grams':2001}]},{'items':[{'label':'rice','grams':100}],'goal':'bad'}]:
        assert client.post('/api/nutrition',json=payload).status_code==422

def test_save_list_delete(client):
    response=client.post('/api/meals',json={'items':[{'label':'rice','grams':100}]}); assert response.status_code==201
    meal_id=response.json()['id']; assert client.get('/api/meals').json()[0]['id']==meal_id
    assert client.delete(f'/api/meals/{meal_id}').status_code==204; assert client.get('/api/meals').json()==[]; assert client.delete(f'/api/meals/{meal_id}').status_code==404

def test_missing_freshness(client):
    assert client.post('/api/freshness',files={'file':('meal.png',image_bytes(),'image/png')}).status_code==503

def test_mock_classifier_integration(tmp_path):
    class Stub(Inference):
        def status(self): return {'classifier':True,'detector':False,'portion':False,'freshness':False}
        def classify(self,image,freshness=False): return [{'label':'fried_rice','confidence':.8},{'label':'rice','confidence':.1}]
    with TestClient(create_app(Store(f'sqlite:///{tmp_path / "stub.db"}'),Stub(tmp_path))) as client:
        data=client.post('/api/analyze',files={'file':('meal.png',image_bytes(),'image/png')}).json()
        assert data['mode']=='classification'; assert data['items'][0]['label']=='fried_rice'; assert data['items'][0]['grams']==180
        assert data['items'][0]['weight_source'].startswith('default serving')
