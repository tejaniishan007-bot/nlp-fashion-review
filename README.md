# Fashion Review Analytics — NLP Practical Exam Set C

An end-to-end Natural Language Processing project that analyses Women's E-Commerce Clothing Reviews and predicts whether a customer would recommend a product.

## Project tasks
1. NLP fundamentals, missing-value handling, RegEx, tokenization, stop-word removal and lemmatization.
2. Bag-of-Words, TF-IDF and N-gram feature extraction.
3. Word2Vec CBoW and Skip-gram embeddings with similarity exploration and PCA.
4. Recommendation classification using BoW, TF-IDF, TF-IDF n-grams and averaged Word2Vec.
5. Rule-based heuristic, VADER sentiment, ML comparison and POS-based complaint phrase extraction.
6. Streamlit app for review prediction.
7. Results summary, reflection, GitHub submission and demonstration video.

## Dataset
Women's E-Commerce Clothing Reviews (Kaggle): https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Place `Womens Clothing E-Commerce Reviews.csv` beside the notebook. The notebook loads it using `index_col=0` and selects the five required columns.

## Installation
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the notebook
Open `NLP_Practical_Exam_SetC.ipynb` in Jupyter or VS Code and run all cells from top to bottom. The notebook creates `text_utils.py`, `recommend_pipeline.pkl`, and (if Gensim is available) `word2vec_skipgram.model`.

## Run the Streamlit app
After running the notebook:
```bash
streamlit run app.py
```
Keep `app.py`, `text_utils.py`, `recommend_pipeline.pkl` and `requirements.txt` in the same project directory.

## Results
Run the notebook to populate actual dataset-specific metrics. Do not report example/estimated scores as measured results.

| Model | Accuracy | Precision (class 0) | Recall (class 0) | F1 (class 0) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always recommends baseline | Run notebook | Run notebook | Run notebook | Run notebook | N/A |
| BoW | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| TF-IDF | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| TF-IDF uni + bigram | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| Averaged Word2Vec | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |

## Deployment
Deploy through Streamlit Community Cloud after pushing the required files to GitHub. Add your public app URL here:
- App URL: **Add after deployment**
- If deployment is blocked: **Deployment blocked — local demo in video**

## Video demonstration
Record a 5–10 minute screen + webcam video explaining the notebook steps and demonstrating positive, negative, mixed and empty-input app cases.
- Video URL: **Add your Google Drive / unlisted YouTube link**

## Submission checklist
- [ ] Notebook runs top-to-bottom without errors.
- [ ] `recommend_pipeline.pkl` and `word2vec_skipgram.model` generated.
- [ ] App works for positive, negative, mixed and empty reviews.
- [ ] Screenshots saved in `outputs/`.
- [ ] Actual metrics and reflection added to README and `summary_report.md`.
- [ ] GitHub repository and video links added.
