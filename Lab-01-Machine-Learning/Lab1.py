#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import re
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# 1.Load the Dataset

# In[2]:


df = pd.read_csv(
    r"C:\Users\Gimha\Downloads\sentiment+labelled+sentences\sentiment labelled sentences\amazon_cells_labelled.txt", 
    sep='\t', 
    header=None, 
    names=['Review', 'Sentiment']
)


# 2.Text Processing -
# The text preprocessing step converts all reviews to lowercase, removes punctuation, and removes unnecessary spaces. This helps create a consistent dataset and improves the quality of text features used by the machine learning model.

# In[3]:


def clean_text(text):
    # Convert text to lowercase
    text = text.lower()
    # Remove unnecessary characters and punctuation (keeps only word characters and spaces)
    text = re.sub(r'[^\w\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Create a clean-text column
df['clean_text'] = df['Review'].apply(clean_text)

# Compare original and preprocessed text
print("--- Task 2: Comparison ---")
print(df[['Review', 'clean_text']].head())
print("\n")


# 3.Explore the text Data -
# The positive reviews contain words such as "good", "great", and "excellent", while negative reviews frequently contain words such as "bad", "poor", and "worst". This indicates that the dataset contains meaningful sentiment-related patterns that can be learned by a classification model

# In[4]:


from collections import Counter

print("--- Task 3: Data Exploration ---")
# Display positive and negative examples
print("Positive Example:", df[df['Sentiment'] == 1]['Review'].iloc[0])
print("Negative Example:", df[df['Sentiment'] == 0]['Review'].iloc[0])

# Identify frequently occurring words (separating positive and negative to observe differences)
positive_words = ' '.join(df[df['Sentiment'] == 1]['clean_text']).split()
negative_words = ' '.join(df[df['Sentiment'] == 0]['clean_text']).split()

print("\nTop 10 Positive Words:", Counter(positive_words).most_common(10))
print("Top 10 Negative Words:", Counter(negative_words).most_common(10))
print("\n")


# 4.Split the Dataset - The dataset was divided into training and testing sets using an 80:20 ratio. The training data is used to train the model, while the testing data is used to evaluate its performance on unseen reviews.

# In[5]:


# Splitting into 80% training and 20% testing data
X = df['clean_text']
y = df['Sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 5.Create the BOW representation - The Bag of Words technique converts text into numerical vectors by counting word occurrences. This allows machine learning algorithms to process textual information in a mathematical format

# In[6]:


# Using CountVectorizer to convert the text into a Bag of Words matrix
vectorizer = CountVectorizer()
X_train_bow = vectorizer.fit_transform(X_train)
X_test_bow = vectorizer.transform(X_test)


# 6.Train a Machine Learning Model -
# Logistic Regression is used to learn patterns from the Bag of Words representation and classify reviews as positive or negative based on their content.

# In[7]:


model = LogisticRegression(random_state=42)
model.fit(X_train_bow, y_train)


# 7.Evaluate the Model's Performance -
# The trained model is evaluated using Accuracy, Precision, Recall, and F1 Score.
# These metrics help measure how well the model predicts sentiment on unseen data.

# In[8]:


y_pred = model.predict(X_test_bow)


# In[9]:


print("\n--- Logistic Regression Evaluation ---")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")


# 8.Test the Model with New Sentences -
# New sample sentences are provided to verify whether the trained model can
# correctly identify positive and negative sentiments in real-world examples.

# In[10]:


print("--- Task 8: Testing New Sentences ---")
new_sentences = [
    "The battery life on this phone is absolutely amazing!",
    "Terrible product, it broke the very first day I used it.",
    "It works okay, but the screen is a bit too small for my liking."
]

# Preprocess the new sentences exactly like the training data
cleaned_new_sentences = [clean_text(sentence) for sentence in new_sentences]

# Transform them into the BOW format using the existing fitted vectorizer
new_sentences_bow = vectorizer.transform(cleaned_new_sentences)

# Predict
predictions = model.predict(new_sentences_bow)

# Display results
for sentence, prediction in zip(new_sentences, predictions):
    sentiment_label = "Positive" if prediction == 1 else "Negative"
    print(f"Sentence: '{sentence}'")
    print(f"Predicted Sentiment: {sentiment_label}\n")

