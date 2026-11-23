# Amazon Video Games Sentiment Analysis

## Project Overview
This project performs sentiment classification on Amazon Video Games reviews using machine learning.

The objective is to classify customer reviews into two sentiment categories:
- Negative: Rating 1–2
- Positive: Rating 4–5
- Rating 3 reviews are excluded.

## Dataset
Dataset: Amazon Reviews 2023 - Video Games

Source: https://amazon-reviews-2023.github.io

Reviews are filtered to include data up to December 31, 2019.

## Methodology
The project uses a machine learning pipeline consisting of:

1. TF-IDF for text feature extraction.
2. Logistic Regression for sentiment classification.
3. Class weighting (balanced) to support balanced classification.

## Data Splitting
The dataset is divided into:
- 80% Training data
- 20% Validation data

Stratified splitting is applied to maintain class proportions.

## Evaluation
The primary evaluation metric is Macro-F1.

Validation Macro-F1: [INSERT YOUR MACRO-F1 SCORE]

Other evaluation metrics include Accuracy, Precision, Recall, and Confusion Matrix.

## Model
The trained model is saved as:
model/sentiment_model.pkl

## Installation
Install the required libraries:

pip install -r requirements.txt
