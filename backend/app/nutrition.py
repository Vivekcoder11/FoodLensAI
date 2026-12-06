import csv
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .config import DATA_DIR

FIELDS = ('kcal', 'protein_g', 'carbs_g', 'fat_g')

def key(text):
    return '_'.join(text.strip().lower().replace('-', ' ').replace('_', ' ').split())

class Catalog:
    def __init__(self, path: Path):
        self.rows = {}
        with path.open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                item = {**row, **{f: float(row[f]) for f in FIELDS}, 'serving_g': float(row['serving_g'])}
                self.rows[key(row['id'])] = item
        if not self.rows:
            raise ValueError('Nutrition catalog is empty')

    def get(self, label):
        return self.rows.get(key(label))

    def calculate(self, label, grams):
        food = self.get(label)
        if food is None or grams is None:
            return None
        return {f: round(food[f] * grams / 100, 2) for f in FIELDS}

    def recommendations(self, labels, goal='similar', limit=5):
        reference = [self.get(x) for x in labels if self.get(x)]
        excluded = {key(x) for x in labels}
        candidates = [v for k, v in self.rows.items() if k not in excluded]
        if not candidates:
            return []
        features = np.array([[v[f] for f in FIELDS] for v in candidates])
        all_features = np.array([[v[f] for f in FIELDS] for v in self.rows.values()])
        scale = np.maximum(all_features.std(axis=0), 1)
        target = np.mean([[v[f] for f in FIELDS] for v in reference], axis=0) if reference else np.median(all_features, axis=0)
        if goal == 'higher_protein':
            target[1] = np.percentile(all_features[:, 1], 90)
        elif goal == 'lower_calorie':
            target[0] = np.percentile(all_features[:, 0], 20)
        nn = NearestNeighbors(n_neighbors=min(limit, len(candidates))).fit(features / scale)
        distances, indices = nn.kneighbors([target / scale])
        return [{**candidates[i], 'distance': round(float(d), 3)} for d, i in zip(distances[0], indices[0])]

catalog = Catalog(DATA_DIR / 'nutrition.csv')
