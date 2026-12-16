# Training — Day 2 Iris model

```bash
pip install -r ml-api/requirements.txt
python ml-api/train.py
uvicorn app:app --app-dir ml-api
curl -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

- Features, in order: sepal length, sepal width, petal length, petal
  width — all in centimetres, all must be finite and positive.
- Model: `StandardScaler` + `LogisticRegression` pipeline, trained on
  a deterministic stratified split (105 train / 45 held out,
  `random_state=42`). The held-out accuracy in
  `ml-api/models/iris_metadata.json` is measured on rows the model
  never saw — quote that file, not a remembered number.
- `/predict` answers 501 `model_not_trained` until `train.py` has run;
  `MODEL_PATH` overrides the model location.
- Reference data for Evidently drift comparison is Day 4; prediction
  logging is Day 4 too. Nothing here logs requests yet.
