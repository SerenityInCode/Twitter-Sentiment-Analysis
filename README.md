# Twitter Sentiment Analysis
 
An NLP pipeline that classifies tweets as **positive** or **negative** using classical machine learning, trained and evaluated on 1.6 million labelled tweets.
 
## Dataset
 
[Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) — 1,600,000 tweets, perfectly balanced (800k negative, 800k positive). Labels were remapped from `0/4` to `0/1`.
 
## Approach
 
1. **Text preprocessing:** removed non-alphabetic characters, lowercased text and removed English stopwords (NLTK)
2. **Stemming:** reduced words to their root form with the Porter Stemmer
3. **Train/test split:** 80/20 stratified split (1.28M train / 320k test)
4. **Feature extraction:** TF-IDF vectorisation, fitted on the training set only to avoid data leakage
5. **Model:** Logistic Regression (scikit-learn)
6. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrix on the held-out test set
 
## Results
 
| Metric | Score |
|---|---|
| Training accuracy | 79.9% |
| **Test accuracy** | **77.7%** |
| F1-score (macro avg) | 0.78 |
 
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.79 | 0.76 | 0.77 |
| Positive | 0.77 | 0.80 | 0.78 |
 
The small gap between training and test accuracy shows the model generalises well, and the balanced precision and recall show it isn't biased towards either class.
 
## Tech stack
 
Python · pandas · NumPy · NLTK · scikit-learn · Google Colab
 
## How to run
 
1. Open `Twitter_Sentiment_Analysis.ipynb` in Google Colab
2. Upload your `kaggle.json` API key (Kaggle → Account → Create New API Token)
3. Run all cells
 
