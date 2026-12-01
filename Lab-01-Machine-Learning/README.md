# Lab 01 - Sentiment Analysis Using Traditional Machine Learning

## Objective

Practice basic Natural Language Processing (NLP) tasks using sentiment analysis and traditional machine learning techniques.

## Tools and Libraries

- Python
- Pandas
- Scikit-learn
- Regular Expressions (re)
- CountVectorizer (Bag of Words)

## Tasks Completed

### 1. Load the Dataset
The sentiment-labelled dataset was loaded using Pandas.

### 2. Text Preprocessing
- Converted text to lowercase
- Removed punctuation and unnecessary characters
- Removed extra whitespace
- Created a clean_text column

### 3. Data Exploration
- Displayed positive and negative review examples
- Identified frequently occurring words
- Observed differences between positive and negative reviews

### 4. Dataset Splitting
The dataset was divided into training data (80%) and testing data (20%).

### 5. Bag of Words Representation
CountVectorizer was used to convert text into numerical vectors.

### 6. Model Training
A Logistic Regression model was trained using the Bag of Words features.

### 7. Model Evaluation
The model was evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score

### 8. Testing New Sentences
The trained model was tested using unseen review sentences to predict sentiment.

## Results

The model successfully classified reviews as positive or negative and achieved good performance on the test dataset.

## Learning Outcomes

- Learned text preprocessing techniques.
- Understood Bag of Words representation.
- Learned how to train and evaluate a sentiment classification model.
- Gained experience with Natural Language Processing workflows.
