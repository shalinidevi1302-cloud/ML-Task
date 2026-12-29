Email / SMS Spam Detection
A machine learning project that classifies text messages as spam or ham (not spam) using TF-IDF and Naive Bayes.

Overview
Spam messages waste time and can trick people with fake prizes or links. This project trains a model to detect them automatically from the message text.

Dataset
SMS Spam Collection (Kaggle): 5,572 labelled messages (4,825 ham, 747 spam). After removing 403 duplicates, 5,169 remain.

Note: this is an SMS dataset, so performance on real emails may differ.

Workflow
Load the dataset
Explore the label and message columns
Split into training (80%) and testing (20%) sets
Convert text to numerical features with TF-IDF
Train a Multinomial Naive Bayes model
Predict spam or ham
Evaluate the model
How It Works
TF-IDF turns each message into numbers. Words that are frequent in a message but rare across other messages get a higher weight. Common English words such as "the" and "is" are removed.
Multinomial Naive Bayes learns how strongly each word is linked to spam or ham, then picks the more likely class. It is fast and works well on text.
The vectorizer is fitted only on the training data, so nothing leaks from the test set.
Results
Tested on 1,034 unseen messages.

Metric	Score
Accuracy	96.6%
Precision (spam)	99.0%
Recall (spam)	74.1%
Predicted ham	Predicted spam
Actual ham	902	1
Actual spam	34	97
Accuracy: share of all messages classified correctly
Precision: of the messages marked spam, how many really were spam
Recall: of the actual spam messages, how many were caught
The model rarely flags a real message as spam, but it misses about a quarter of spam messages.

Tech Stack
Python, pandas, scikit-learn, matplotlib, Jupyter Notebook

Future Improvements
Tune the Naive Bayes smoothing parameter to improve recall
Compare with Logistic Regression and SVM
