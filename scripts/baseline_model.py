import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

def load_data(jsonl_path):
    """Loads the labeled JSONL data into a pandas DataFrame and filters for valid samples."""
    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    # Drop rows missing essential text or labels
    df = df.dropna(subset=['viral_caption_guess', 'manipulation_type'])
    
    # Filter out classes with too few examples to allow safe stratification
    class_counts = df['manipulation_type'].value_counts()
    valid_classes = class_counts[class_counts > 5].index
    df = df[df['manipulation_type'].isin(valid_classes)]
    
    return df

def main():
    data_path = "data/labeled.jsonl"
    print(f"Loading data from {data_path}...")
    df = load_data(data_path)
    print(f"Total usable records: {len(df)}")
    print("\nClass distribution:")
    print(df['manipulation_type'].value_counts())
    
    X = df['viral_caption_guess']
    y = df['manipulation_type']

    # Stratified Train/Test Split (80/20) to handle class skew safely
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        random_state=42, 
        stratify=y
    )
    print(f"\nTraining set size: {len(X_train)} | Test set size: {len(X_test)}")

    # Build the TF-IDF + Logistic Regression Pipeline with balanced class weights
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000, 
            ngram_range=(1, 2), 
            min_df=2
        )),
        ('clf', LogisticRegression(
            class_weight='balanced', # Crucial for handling your imbalanced manipulation types
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train the model
    print("\nTraining TF-IDF + Logistic Regression baseline model...")
    pipeline.fit(X_train, y_train)

    # Evaluate the model
    print("\n================ EVALUATION REPORT ================")
    predictions = pipeline.predict(X_test)
    print(classification_report(y_test, predictions))

    # Confusion Matrix for Error Analysis
    print("\n================ CONFUSION MATRIX ================")
    cm = confusion_matrix(y_test, predictions, labels=pipeline.classes_)
    cm_df = pd.DataFrame(cm, index=pipeline.classes_, columns=pipeline.classes_)
    print(cm_df)

    # Output sample misclassifications to support Phase 4.2 Error Analysis
    print("\n================ SAMPLE MISCLASSIFICATIONS ================")
    test_df = pd.DataFrame({'Text': X_test, 'Actual': y_test, 'Predicted': predictions})
    errors = test_df[test_df['Actual'] != test_df['Predicted']]
    
    for _, row in errors.sample(min(5, len(errors))).iterrows():
        print(f"Caption: {row['Text']}")
        print(f"Actual Type: {row['Actual']} | Predicted Type: {row['Predicted']}\n")

if __name__ == "__main__":
    main()