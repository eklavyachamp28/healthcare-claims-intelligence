# Healthcare Claims Intelligence

A small NLP classification project that routes synthetic healthcare claim descriptions into operational categories and flags uncertain predictions for human review. It uses synthetic examples only; do not submit real patient or claims data.

## What it demonstrates
- Text preprocessing with word- and character-level TF-IDF features
- Logistic-regression multi-class classification
- Confidence-based review routing
- Reproducible train/test split and classification metrics
- FastAPI prediction endpoint

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```
Open http://127.0.0.1:8000/docs.

## Example
```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"description":"Provider submitted an outpatient imaging claim with missing authorization"}'
```

The training script saves `claims_model.joblib`; train before starting the API. This is a portfolio demonstration, not a clinical, coverage or payment decision system. Real deployment requires representative approved data, privacy/security review, bias and subgroup evaluation, human oversight, audit trails and validation with domain experts.

## Stack
Python · pandas · scikit-learn · joblib · FastAPI · pytest

## Transformer NLP extension (optional)
Install `pip install -r requirements-transformers.txt` to enable a **Hugging Face Transformers** zero-shot classification baseline using `facebook/bart-large-mnli`. Model weights are downloaded on first use; inference can be slow on CPU.

```python
from transformer_classifier import classify_claim
print(classify_claim("The claim was rejected due to missing prior authorization"))
```

The extension maps predictions to six operational categories and routes low-confidence results to human review. It is a separate optional baseline from the TF-IDF model, not a fine-tuned or clinically validated system. Never submit patient-identifiable data.

## API readiness and human review

`GET /health` reports whether `claims_model.joblib` exists through `model_loaded`. Start Uvicorn from the directory containing that artifact. A classification request returns HTTP 503 if it is missing. The API routes predictions below its 0.55 confidence threshold to `human_review` and includes the threshold in the response.

A classification response includes the predicted `category` and its `confidence` even when `route` is `human_review`. Use the route to decide whether to review the prediction before acting on it. A confidence of exactly 0.55 follows the `auto_triage` path.

The `description` field must contain between 8 and 5,000 characters. Requests outside that range receive HTTP 422 before inference. Keep inputs synthetic when trying the example.

A whitespace-only description also returns HTTP 422, even when it meets the length requirement. Include claim details in the description so the classifier has text to score.
