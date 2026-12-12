# 📩 SMS Spam Classifier

A machine learning project that classifies SMS messages as **Spam** or **Ham (not spam)**. It compares 11 ML models plus Voting and Stacking ensembles, and the final **TF-IDF + Multinomial Naive Bayes** model is served through a simple Streamlit app where you can type any message and get an instant prediction.

---

## 🚀 Features

- Complete text preprocessing pipeline (lowercase, tokenization, stopword and punctuation removal, stemming)
- EDA with message length analysis, word clouds and most common spam/ham words
- 11 classifiers compared on **Accuracy** and **Precision**, plus Voting and Stacking ensembles
- Final model chosen for **high precision**, so genuine messages are almost never marked as spam
- Interactive **Streamlit** app for real-time prediction

---

## 🗂️ Project Structure

```
spam-classifier/
│
├── spam-msg-classifier.ipynb   # Cleaning, EDA, preprocessing, model building and comparison
├── spam.csv                    # Dataset
├── app.py                      # Streamlit web app
├── model.pkl                   # Trained Multinomial Naive Bayes model
├── vectorizer.pkl              # Fitted TF-IDF vectorizer (max_features=3000)
├── requirements.txt            # Dependencies
└── README.md
```

---

## 📊 Dataset

- **Source:** [SMS Spam Collection dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (`spam.csv`)
- **Raw size:** 5,572 messages, **5,169** after removing 403 duplicates
- **Classes:** 4,516 ham (87.4%) and 653 spam (12.6%)
- The dataset is **imbalanced**, so Precision (and Recall) matter more than plain Accuracy.

**Key EDA insight:** spam messages are much longer, averaging about 138 characters and 28 words, compared to about 70 characters and 17 words for ham.

---

## 🧠 Approach

1. **Data cleaning:** dropped 3 empty columns, renamed columns to `Target` and `Text`, label-encoded (ham = 0, spam = 1), removed duplicates
2. **EDA:** class distribution, character/word/sentence counts, correlation heatmap, word clouds, top 30 words in spam and ham
3. **Preprocessing (`transform_text`):** lowercase → NLTK tokenization → keep alphanumeric tokens → remove stopwords and punctuation → Porter stemming
4. **Vectorization:** `TfidfVectorizer(max_features=3000)`
5. **Train/test split:** 80/20 with `random_state=42`
6. **Model building:** Naive Bayes variants, 11 classifiers, then Voting and Stacking ensembles
7. **Deployment:** saved `tfidf` and `MultinomialNB` with `pickle` and built the Streamlit app

---

## 📈 Results

Test set = 1,034 messages (20% split).

| Model | Accuracy | Precision |
|-------|----------|-----------|
| KNN | 0.9052 | 1.0000 |
| **Multinomial NB (final)** | **0.9729** | **0.9916** |
| Random Forest | 0.9710 | 0.9915 |
| Extra Trees | 0.9749 | 0.9612 |
| SVC (sigmoid) | 0.9768 | 0.9549 |
| Gradient Boosting | 0.9478 | 0.9505 |
| XGBoost | 0.9691 | 0.9449 |
| Bagging | 0.9603 | 0.8824 |
| Logistic Regression | 0.9478 | 0.8640 |
| Decision Tree | 0.9323 | 0.8205 |
| AdaBoost | 0.9139 | 0.7917 |
| Voting (SVC + NB + ET, soft) | 0.9807 | 0.9845 |
| Stacking (SVC + NB + ET → RF) | 0.9816 | 0.9632 |

### Final model: Multinomial Naive Bayes

| Metric | Score |
|--------|-------|
| Accuracy | 97.29% |
| Precision | 99.16% |
| Recall | 81.38% |
| F1-score | 89.4% |

**Confusion matrix:**

|  | Predicted Ham | Predicted Spam |
|--|---------------|----------------|
| **Actual Ham** | 888 | 1 |
| **Actual Spam** | 27 | 118 |

Only **1 genuine message** was wrongly flagged as spam, which is why Naive Bayes was chosen. KNN has 100% precision but only 90.5% accuracy, so it misses too much spam. The Voting classifier gives the best accuracy (98.07%) with 98.45% precision, and is a good option if you want a better balance.

---

## ⚙️ Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/spam-classifier.git
cd spam-classifier

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**requirements.txt**

```
pandas
numpy
matplotlib
seaborn
scikit-learn
nltk
wordcloud
xgboost
streamlit
```

Download the NLTK data once:

```python
import nltk
nltk.download('punkt_tab')
nltk.download('stopwords')
```

> **Note:** In the notebook, update the `spam.csv` path in the data loading cell to match your own system.

---

## ▶️ Run the App

```bash
streamlit run app.py
```

Open `http://localhost:8501`, type a message and click **Predict**. The app applies the same `transform_text` preprocessing, then `vectorizer.pkl` and `model.pkl`.

### Example

| Message | Prediction |
|---------|------------|
| "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121 to receive entry" | 🚨 Spam |
| "Hey, are we meeting at 6 pm today?" | ✅ Ham |

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, NLTK, XGBoost, WordCloud, Matplotlib, Seaborn
- **App:** Streamlit
- **Environment:** Jupyter Notebook

---

## 🔮 Future Improvements

- Handle class imbalance with SMOTE or class weights to improve spam recall
- Tune hyperparameters (`max_features`, n-grams, `alpha`) with GridSearchCV
- Try deep learning models (LSTM / BERT)
- Deploy on Streamlit Community Cloud or Hugging Face Spaces

---

## 👤 Author

**Vinay Ghodake**
BTech CSE (AI/ML), Mumbai University

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
