import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')
DATA_DIR = Path(os.getenv('FOOD_DATA_DIR', ROOT / 'data')).resolve()
MODEL_DIR = Path(os.getenv('FOOD_MODEL_DIR', ROOT / 'models')).resolve()
DATABASE_URL = os.getenv('DATABASE_URL', f'sqlite:///{(ROOT / "food_lens.db").as_posix()}')
ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',')
MAX_UPLOAD = 8 * 1024 * 1024
