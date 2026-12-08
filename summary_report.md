# Summary Report — Fashion Review Analytics

## Business problem and dataset
The project supports an e-commerce quality and returns team by identifying reviews that indicate a customer may not recommend a clothing product. The dataset is Women's E-Commerce Clothing Reviews from Kaggle. It contains review titles/text, ratings, recommendation labels and department information. The supplied CSV has 23,486 rows before cleaning; the notebook prints the exact post-cleaning row count and missing-text count.

## Preprocessing and features
Missing Review Text rows are removed and missing titles are replaced with empty strings. The title and review are combined into `full_text`. A stratified 80/20 train-test split is made before fitting feature extractors. The cleaning function lowercases text, expands n't contractions, removes non-letter characters, tokenizes, removes English stop words while retaining negation words (`not`, `no`, `nor`), and lemmatizes. The project compares Bag-of-Words, TF-IDF, bigrams and Word2Vec CBoW/Skip-gram embeddings.

## Model performance
The notebook evaluates an always-recommends baseline and four supervised approaches. It reports accuracy, precision, recall and F1 for class 0 (not recommended), plus ROC-AUC. Fill this section using the actual model comparison table after running the notebook:

- Best feature/model: **[fill from notebook]**
- Class-0 recall: **[fill]**
- Class-0 F1: **[fill]**
- ROC-AUC: **[fill]**
- Baseline accuracy and class-0 recall: **[fill]**

The baseline can have apparently strong accuracy because the recommended class is the majority class, while it fails to detect the minority not-recommended class. Balanced class weights help the classifier pay more attention to the minority class.

## Alternative approaches and POS tagging
The project compares a keyword heuristic, VADER sentiment scoring and supervised machine learning. The heuristic is easy to explain but can be fooled by negation and context. VADER is fast and does not require task-specific model training, but its general sentiment lexicon may not understand fashion-specific complaints. The supervised model uses labelled examples and is evaluated on held-out reviews. POS tagging extracts adjective+noun phrases from negative reviews, helping reveal recurring quality concerns such as poor fabric, bad fit or thin material. Add the top phrases and department identified by your actual notebook output.

## Streamlit app and next steps
The Streamlit app accepts a review title and text, predicts recommendation probability, displays review statistics and flags reviews for the quality team based on a threshold. Future improvements include better Hinglish/multilingual preprocessing, more labelled data, model monitoring, richer product/department features and transformer-based language models.
