import pandas as pd
import numpy as np
import re
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

ENGLISH_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
    'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she',
    'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their',
    'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that',
    'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an',
    'the', 'and', 'but', 'if', 'or', 'because', 'until', 'while', 'of', 'at',
    'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
    'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then',
    'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each',
    'few', 'more', 'most', 'other', 'some', 'such', 'only', 'own', 'same',
    'so', 'than', 'too', 'very', 'just', 'now'
}

NEGATION_WORDS = {'not', 'no', 'never', 'nor', 'none', 'nothing', 'nowhere', 'hardly', 'scarcely', 'barely'}

def clean_text(text):
    text = re.sub(r'<br />', ' ', text)
    text = text.lower()
    text = re.sub(r"can't", "cannot", text)
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'s", " is", text)
    text = re.sub(r"'d", " would", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'t", " not", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'m", " am", text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOPWORDS or word in NEGATION_WORDS]
    return words

def load_data():
    labeled = pd.read_csv('labeledTrainData.tsv/labeledTrainData.tsv', sep='\t')
    try:
        unlabeled = pd.read_csv('unlabeledTrainData.tsv/unlabeledTrainData.tsv', sep='\t')
    except:
        unlabeled = None
    try:
        test = pd.read_csv('testData.tsv/testData.tsv', sep='\t')
    except:
        test = None
    return labeled, unlabeled, test

def train_word2vec(sentences, vector_size=300, window=5, min_count=5):
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=4,
        epochs=10,
        sg=0,
        seed=42
    )
    return model

def get_sentence_vector(model, words, vector_size=300):
    vectors = []
    for word in words:
        if word in model.wv:
            vectors.append(model.wv[word])
    if len(vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)

def main():
    print("Loading data...")
    labeled, unlabeled, test = load_data()
    print(f"Labeled samples: {len(labeled)}")
    
    print("Preprocessing text...")
    labeled['clean_review'] = labeled['review'].apply(clean_text)
    
    all_sentences = labeled['clean_review'].tolist()
    if unlabeled is not None:
        unlabeled['clean_review'] = unlabeled['review'].apply(clean_text)
        all_sentences.extend(unlabeled['clean_review'].tolist())
        print(f"Using {len(labeled)} labeled + {len(unlabeled)} unlabeled for Word2Vec training")
    else:
        print(f"Using {len(labeled)} labeled only for Word2Vec training")
    
    print("Training Word2Vec model...")
    model = train_word2vec(all_sentences)
    print(f"Word2Vec vocabulary size: {len(model.wv)}")
    
    print("Generating sentence vectors...")
    X_train = np.array([get_sentence_vector(model, words) for words in labeled['clean_review']])
    y_train = labeled['sentiment'].values
    
    print("Training Logistic Regression model...")
    clf = LogisticRegression(max_iter=2000, C=4.0, random_state=42)
    clf.fit(X_train, y_train)
    
    print("Cross-validation (AUC)...")
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"Mean AUC: {np.mean(cv_scores):.4f} (std: {np.std(cv_scores):.4f})")
    
    if test is not None:
        print("Processing test data...")
        test['clean_review'] = test['review'].apply(clean_text)
        X_test = np.array([get_sentence_vector(model, words) for words in test['clean_review']])
        
        print("Predicting probabilities...")
        test['sentiment'] = clf.predict_proba(X_test)[:, 1]
        
        print("Saving submission.csv...")
        test[['id', 'sentiment']].to_csv('submission.csv', index=False)
        print("Done!")
    else:
        print("Test data not found. Generating sample submission with predictions on training data...")
        train_preds = clf.predict_proba(X_train)[:, 1]
        labeled['sentiment'] = train_preds
        labeled[['id', 'sentiment']].to_csv('submission.csv', index=False)
        print("Generated submission.csv with training data predictions")

if __name__ == '__main__':
    main()
