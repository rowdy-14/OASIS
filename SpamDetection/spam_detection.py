# Email Spam Detection with Machine Learning
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import ssl
import urllib.request
import os
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Fix SSL certificate issue for NLTK downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download necessary NLTK data with error handling
print("Downloading NLTK data...")
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    print("NLTK data downloaded successfully")
except Exception as e:
    print(f"Error downloading NLTK data: {e}")
    print("Using alternative method...")
    
    # Manual download or alternative approach
    try:
        # Create necessary directories
        nltk_dir = os.path.join(os.path.expanduser("~"), "nltk_data")
        corpora_dir = os.path.join(nltk_dir, "corpora")
        tokenizers_dir = os.path.join(nltk_dir, "tokenizers")
        
        for dir_path in [nltk_dir, corpora_dir, tokenizers_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
        
        # Create minimal stopwords file
        stopwords_content = """i
me
my
myself
we
our
ours
ourselves
you
your
yours
yourself
yourselves
he
him
his
himself
she
her
hers
herself
it
its
itself
they
them
their
theirs
themselves
what
which
who
whom
this
that
these
those
am
is
are
was
were
be
been
being
have
has
had
having
do
does
did
doing
a
an
the
and
but
if
or
because
as
until
while
of
at
by
for
with
about
against
between
into
through
during
before
after
above
below
to
from
up
down
in
out
on
off
over
under
again
further
then
once
here
there
when
where
why
how
all
any
both
each
few
more
most
other
some
such
no
nor
not
only
own
same
so
than
too
very
s
t
can
will
just
don
should
now"""
        
        with open(os.path.join(corpora_dir, "stopwords", "english"), "w") as f:
            f.write(stopwords_content)
            
        print("Created minimal stopwords file")
    except Exception as inner_e:
        print(f"Could not create stopwords file: {inner_e}")

print("Loading dataset...")

# Try to load the dataset from multiple sources
try:
    # Try to load from local file first
    df = pd.read_csv('spam.csv', encoding='latin-1')
    print("Dataset loaded from local file")
except:
    try:
        # Try to load from URL
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
        print("Dataset loaded from URL")
    except:
        # If all else fails, create a sample dataset
        print("Could not download dataset, creating sample data...")
        data = {
            'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam'],
            'message': [
                'Hey, how are you doing today?',
                'Free money!!! Claim your $1000 prize now!',
                'Remember to buy milk on your way home',
                'You have won a free iPhone! Click here to claim',
                'Lets meet for lunch tomorrow',
                'URGENT: You have won a lottery prize of $5000!',
                'Can we reschedule our meeting to next week?',
                'Congratulations! You are selected for a free cruise vacation!'
            ]
        }
        df = pd.DataFrame(data)
        print("Sample dataset created for demonstration")

# Data cleaning and exploration
print("\nDataset Info:")
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nLabel distribution:")
print(df['label'].value_counts())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Clean the dataset - drop unnecessary columns and handle missing values
# Keep only relevant columns
if df.shape[1] > 2:
    df = df.iloc[:, :2]
    df.columns = ['label', 'message']

# Remove duplicates
df = df.drop_duplicates()
print(f"\nShape after removing duplicates: {df.shape}")

# Text preprocessing
ps = PorterStemmer()

# Create a custom stopwords list if NLTK stopwords couldn't be downloaded
custom_stopwords = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
    'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
    'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
    'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
    'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here',
    'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more',
    'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'
}

corpus = []

for i in range(len(df)):
    # Remove non-alphabetic characters
    review = re.sub('[^a-zA-Z]', ' ', df['message'].iloc[i])
    # Convert to lowercase
    review = review.lower()
    # Split into words
    review = review.split()
    # Remove stopwords and apply stemming
    review = [ps.stem(word) for word in review if word not in custom_stopwords]
    # Join back to string
    review = ' '.join(review)
    corpus.append(review)

# Create Bag of Words model
cv = CountVectorizer(max_features=2000)  # Reduced features to prevent memory issues
X = cv.fit_transform(corpus).toarray()

# Convert labels to numerical values
y = pd.get_dummies(df['label'])
# Check which column represents spam (should be the second one)
if len(y.columns) > 1:
    y = y.iloc[:, 1].values  # 1 for spam, 0 for ham
else:
    # If there's only one column, all emails are the same type
    y = y.iloc[:, 0].values
    print("Warning: Only one class found in the dataset")

print(f"\nFeature matrix shape: {X.shape}")
if len(y.shape) > 1:
    print(f"Target vector shape: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Train and evaluate multiple models
models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Support Vector Machine': SVC(kernel='linear', probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42)  # Reduced estimators
}

results = {}

print("\nTraining models...")
for name, model in models.items():
    try:
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }
        
        print(f"{name} Accuracy: {accuracy:.4f}")
    except Exception as e:
        print(f"Error training {name}: {e}")

if not results:
    print("No models were trained successfully. Using a simple baseline...")
    # Create a simple baseline model
    from sklearn.dummy import DummyClassifier
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    y_pred = baseline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    results['Baseline'] = {
        'model': baseline,
        'accuracy': accuracy,
        'predictions': y_pred
    }
    print(f"Baseline Accuracy: {accuracy:.4f}")

# Find the best model
if results:
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']
    best_accuracy = results[best_model_name]['accuracy']

    print(f"\nBest model: {best_model_name} with accuracy: {best_accuracy:.4f}")

    # Detailed evaluation of the best model
    print(f"\nDetailed evaluation for {best_model_name}:")
    y_pred_best = results[best_model_name]['predictions']
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_best))

    # Visualizations
    plt.figure(figsize=(15, 5))

    # 1. Label distribution
    plt.subplot(1, 3, 1)
    df['label'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Distribution of Spam vs Ham')
    plt.xlabel('Email Type')
    plt.ylabel('Count')
    plt.xticks(rotation=0)

    # 2. Model comparison
    plt.subplot(1, 3, 2)
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    plt.bar(model_names, accuracies, color=['lightblue', 'lightgreen', 'lightcoral', 'lightsalmon'])
    plt.title('Model Accuracy Comparison')
    plt.xlabel('Model')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)

    # 3. Confusion matrix for best model
    plt.subplot(1, 3, 3)
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title(f'Confusion Matrix for {best_model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')

    plt.tight_layout()
    plt.show()

    # Create a function to predict spam
    def predict_spam(email_text):
        # Preprocess the text
        review = re.sub('[^a-zA-Z]', ' ', email_text)
        review = review.lower()
        review = review.split()
        review = [ps.stem(word) for word in review if word not in custom_stopwords]
        review = ' '.join(review)
        
        # Transform using the same vectorizer
        email_vec = cv.transform([review]).toarray()
        
        # Make prediction
        try:
            prediction = best_model.predict(email_vec)
            probability = best_model.predict_proba(email_vec)
            
            if prediction[0] == 1:
                result = "SPAM"
                confidence = probability[0][1]
            else:
                result = "HAM (Not Spam)"
                confidence = probability[0][0]
            
            return result, confidence
        except:
            return "ERROR", 0.0

    # Test the function with examples
    test_emails = [
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim your prize now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "Your account has been compromised. Click this link to secure your account immediately!",
        "Reminder: Your doctor's appointment is scheduled for tomorrow at 3 PM.",
        "URGENT: You have been selected for a free iPhone. Claim now before it's too late!"
    ]

    print("\nTesting the spam detector with sample emails:")
    for i, email in enumerate(test_emails, 1):
        result, confidence = predict_spam(email)
        print(f"\nEmail {i}:")
        print(f"Text: {email}")
        print(f"Prediction: {result}")
        print(f"Confidence: {confidence:.4f}")

    # Save the model and vectorizer for future use
    import joblib

    joblib.dump(best_model, 'spam_detector_model.pkl')
    joblib.dump(cv, 'count_vectorizer.pkl')

    print("\nModel and vectorizer saved successfully!")
    print("You can use these files to make predictions without retraining the model.")
else:
    print("No models were trained successfully. Please check your data and try again.")

print("\nProgram completed successfully!")