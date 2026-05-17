import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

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
    return text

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

def main():
    print("Loading data...")
    labeled, unlabeled, test = load_data()
    print(f"Labeled samples: {len(labeled)}")
    
    print("Preprocessing text...")
    labeled['clean_review'] = labeled['review'].apply(clean_text)
    
    all_text = labeled['clean_review'].tolist()
    if unlabeled is not None:
        unlabeled['clean_review'] = unlabeled['review'].apply(clean_text)
        all_text.extend(unlabeled['clean_review'].tolist())
        print(f"Using {len(labeled)} labeled + {len(unlabeled)} unlabeled")
    else:
        print(f"Using {len(labeled)} labeled only")
    
    print("Building TF-IDF features...")
    tfidf = TfidfVectorizer(
        stop_words=list(ENGLISH_STOPWORDS),
        max_features=8000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9
    )
    tfidf.fit(all_text)
    
    X_train = tfidf.transform(labeled['clean_review']).toarray()
    y_train = labeled['sentiment'].values
    
    print("Training model...")
    clf = LogisticRegression(max_iter=2000, C=4.0, random_state=42)
    clf.fit(X_train, y_train)
    
    if test is not None:
        print("Processing test data...")
        test['clean_review'] = test['review'].apply(clean_text)
        X_test = tfidf.transform(test['clean_review']).toarray()
        
        print("Predicting...")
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