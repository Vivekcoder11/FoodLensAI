"""Feature contract for measured-weight regression."""
import pandas as pd

def portion_features(label, area_fraction, plate_diameter_cm):
    return pd.DataFrame([{'label': label, 'area_fraction': area_fraction, 'plate_diameter_cm': plate_diameter_cm}])
