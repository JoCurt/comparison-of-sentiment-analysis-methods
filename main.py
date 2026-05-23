#### LEXICON-BASED SENTIMENT ANALYSIS ####

import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer as VaderSentimentAnalyzer
from GerVADER.vaderSentimentGER import SentimentIntensityAnalyzer as GerVaderSentimentAnalyzer
from sklearn.metrics import classification_report

# Load data
df = pd.read_csv(
    "SB10k/test.tsv",
    sep="\t",
    header=None
)

df.rename(columns={
    0: "id",
    1: "sentiment",
    2: "text",
    3: "normalized",
    4: "POS-tags",
    5: "dependency labels",
    6: "additional annotations"
}, inplace=True)

# Analyzers
vader_analyzer = VaderSentimentAnalyzer()
ger_vader_analyzer = GerVaderSentimentAnalyzer()

# Convert score to label
def get_sentiment(score):
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    else:
        return "neutral"

# Compute VADER scores
df["vader_compound"] = df["normalized"].apply(
    lambda x: vader_analyzer.polarity_scores(str(x))["compound"]
)

df["vader_sentiment"] = df["vader_compound"].apply(get_sentiment)

# Compute GerVADER scores
df["ger_vader_compound"] = df["normalized"].apply(
    lambda x: ger_vader_analyzer.polarity_scores(str(x))["compound"]
)

df["ger_vader_sentiment"] = df["ger_vader_compound"].apply(get_sentiment)

# Filter labels
allowed = {"positive", "negative", "neutral"}
filtered_df = df[df["sentiment"].isin(allowed)]

# VADER evaluation
vader_accuracy = (
    filtered_df["sentiment"] == filtered_df["vader_sentiment"]
).mean()

print("### LEXICON-BASED ### \n### VADER Analysis ###")
print("Accuracy:", vader_accuracy)

print(classification_report(
    filtered_df["sentiment"],
    filtered_df["vader_sentiment"]
))

# GerVADER evaluation
ger_vader_accuracy = (
    filtered_df["sentiment"] == filtered_df["ger_vader_sentiment"]
).mean()

print("### LEXICON-BASED ### \n### GerVADER Analysis ###")
print("Accuracy:", ger_vader_accuracy)

print(classification_report(
    filtered_df["sentiment"],
    filtered_df["ger_vader_sentiment"]
))



#### MACHINE-LEARNING-BASED SENTIMENT ANALYSIS #####

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Load data
train_df = pd.read_csv("SB10k/train.tsv", sep="\t", header=None)
test_df = pd.read_csv("SB10k/test.tsv", sep="\t", header=None)

columns = [
    "id",
    "sentiment",
    "text",
    "normalized",
    "POS-tags",
    "dependency labels",
    "additional annotations"
]

train_df.columns = columns
test_df.columns = columns

TEXT_COLUMN = "normalized"
LABEL_COLUMN = "sentiment"

X_train = train_df[TEXT_COLUMN]
y_train = train_df[LABEL_COLUMN]

X_test = test_df[TEXT_COLUMN]
y_test = test_df[LABEL_COLUMN]

# Build model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        max_features=10000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train only on train.tsv
model.fit(X_train, y_train)

# 4. Predict on test.tsv
y_pred = model.predict(X_test)

# Evaluate
print("### MACHINE-LEARNING-BASED ### \n### TF-IDF + Trained Logistic Regression ###")
print("Accuracy:", accuracy_score(y_test, y_pred))
print()

print(classification_report(
    y_test,
    y_pred,
    labels=["positive", "neutral", "negative"]
))
