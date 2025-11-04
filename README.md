# Fake News Prediction using TF-IDF and Logistic Regression

## Project Overview
This project focuses on detecting **fake news articles** using **Natural Language Processing (NLP)** and **Machine Learning** techniques.  
The goal is to build a classification model that can accurately distinguish between **real** and **fake** news based on the text content of articles.


## Objectives
- Preprocess and clean a large text dataset of news articles.
- Apply **TF-IDF vectorization** to represent text numerically.
- Train a **Logistic Regression** model for binary classification.
- Evaluate the model using standard performance metrics.


## Dataset
The dataset used in this project is publicly available on Kaggle:  
📎 [Fake News Classification Dataset – by Saurabh Shahane](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)

> Due to GitHub's file size limit, the dataset is **not included** in this repository.  
> You can download it directly from the link above and place it in your project directory before running the notebook.


## Data Preprocessing
Text data underwent several preprocessing steps:
- Removal of punctuation, numbers, and non-alphabetic characters  
- Conversion to lowercase  
- Stopword removal (`stop_words='english'`)  
- TF-IDF vectorization with controlled vocabulary (`min_df=0.01`, `max_df=0.9`)  

## Model Development
A Logistic Regression model was trained using the TF-IDF features.  
The dataset was split into training and test sets before vectorization to prevent data leakage.

**Training Steps:**
- Split the dataset: `train_test_split(text, labels, test_size=0.2, random_state=42)`
- Fit the TF-IDF vectorizer on training data only.
- Train Logistic Regression:
  ```python
  from sklearn.linear_model import LogisticRegression
  model = LogisticRegression(max_iter=200)
  model.fit(X_train_tfidf, y_train)
- Evaluate using precision, recall, F1-score, and confusion matrix.

## Insights
- The model achieved **~94% accuracy**, showing strong generalization ability.
- Precision and recall are well balanced, indicating low false positives and false negatives.
- Text preprocessing and TF-IDF feature engineering significantly improved performance.

## Future Improvements
- Implement lemmatization instead of stemming for better linguistic accuracy.
- Experiment with n-grams in TF-IDF.
- Try more advanced models like SVM, Random Forest, or BERT for deeper context understanding.

## Technologies Used
- **Python** 
- **scikit-learn**
- **pandas, numpy**
- **nltk** (for stopwords and stemming)
- **re** (for regex text cleaning)

## How to Run
1. **Clone this repository**
   ```bash
   git clone https://github.com/yourusername/fake-news-classification.git  

2. Install dependencies
``` bash
  pip install -r requirements.txt
```

3. Download the dataset from Kaggle

4. Run the Jupyter notebook or Python script
```bash
jupyter notebook FakeNewsPrediction.ipynb
```

## Author

- **Balqees Titilope**
- **Frontend Developer & AI Enthusiast**

- Email: titilopebalikis806@gmail.com
- LinkedIn: linkedin.com/in/balikis-titilope
- GitHub: github.com/balikis-titilope


If you like this project, don't forget to ⭐ star the repo!
