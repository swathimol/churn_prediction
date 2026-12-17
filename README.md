# Bank Fraud Detection API (Cloud Deployment Demo)

## Files
| File | Purpose |
|---|---|
| train_model.py | Creates synthetic data, trains model, saves model.pkl |
| app.py | FastAPI app with /predict endpoint |
| requirements.txt | Libraries the cloud must install |
| Dockerfile | Container recipe (used by Hugging Face; optional on Render) |
| model.pkl | Trained model (commit this to GitHub) |

## 1. Run on localhost
    pip install -r requirements.txt
    python train_model.py
    uvicorn app:app --reload
Open http://127.0.0.1:8000/docs

## 2. Deploy on Render
1. Push this folder to a GitHub repo (include model.pkl).
2. Go to render.com, sign in with GitHub.
3. New + > Web Service > select your repo.
4. Settings:
   - Language: Python 3
   - Build Command: pip install -r requirements.txt
   - Start Command: uvicorn app:app --host 0.0.0.0 --port $PORT
   - Instance Type: Free
5. Click Create Web Service. Wait for the build.
6. Your URL: https://your-service.onrender.com/docs
(Free tier sleeps when idle, so the first request takes ~30-60 s.)

## 3. Deploy on Hugging Face Spaces
1. huggingface.co > New Space. SDK: Docker. Visibility: Public.
2. Upload app.py, model.pkl, requirements.txt, Dockerfile.
3. Rename HF_SPACE_README.md to README.md (the header tells HF to use Docker and port 7860).
4. The Space builds automatically.
5. Your URL: https://YOUR-USERNAME-YOUR-SPACE.hf.space/docs

## 4. Test the live API
    curl -X POST https://YOUR-URL/predict \
      -H "Content-Type: application/json" \
      -d '{"amount":950,"hour":2,"distance_from_home_km":420,"is_foreign":1,"txn_last_24h":6,"account_age_days":30,"is_online":1}'
