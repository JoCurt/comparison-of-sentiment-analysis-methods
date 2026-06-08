# Sentiment Analysis Comparison

This project aims to compare lexicon-based and machine-learning based approaches to sentiment analysis on German tweets.

This project evaluates:
- Vader
- GerVader
- a simple ml classifyer

The dataset used is a snapshot of the [SB10k](https://spinningbytes.com/more/resources/) 
dataset imported via a [huggingface repository](https://huggingface.co/datasets/Alienmaster/SB10k).

## Methods
### Lexicon Based
- Vader
- GerVader

### Machine Learning
- TF-IDF with logistic regression

## Dataset
The data set consists of german tweets with several annotations with the most important for this project being the 
sentiment annotations, which label the tweets either as "positive", "negative" or "neutral".


## Requirements

- Python 3.11+
- scikit-learn
- pandas
- nltk
- vaderSentiment

The tool gerVader has to be installed. To do this you have to clone the 
[gerVader repository](https://github.com/KarstenAMF/GerVADER) into your project folder. <br>
The [SB10k dataset](https://spinningbytes.com/more/resources/) also has to be cloned into your project folder.
