import json
from pathlib import Path
p=Path('database')/ 'audio_predictions.json'
with p.open('r',encoding='utf-8') as f:
    d=json.load(f)
print('Total entries:', len(d))
print('Unique keys:', len(set(d.keys())))
