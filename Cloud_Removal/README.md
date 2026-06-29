# Generative AI Cloud Removal for LISS-IV

## Run training
python training/train.py

## Run API
uvicorn deployment.api:app --reload --port 8000

## Run frontend
streamlit run deployment/web_app.py

## Predict
python inference/predict.py --input data/liss4_cloudy/sample.png
