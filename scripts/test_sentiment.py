# Test sentiment analysis for Task 1
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
from collections import Counter

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

# Initialize
analyzer = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Create dummy data for testing
dummy_data = {
    'Primary Key': [1, 2, 3, 4, 5],
    'Title': ['Great TV', 'Poor quality', 'Excellent value', 'Disappointed', 'Amazing features'],
    'Review Text': [
        'This TV is amazing with great picture quality and sound.',
        'The TV broke after a week, very disappointed with the build quality.',
        'Excellent value for money, highly recommend this purchase.',
        'Poor customer service and the product arrived damaged.',
        'Amazing features and easy to use, love the smart capabilities.'
    ],
    'Date': ['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05'],
    'Rating': [5, 1, 5, 2, 5],
    'Source': ['Best Buy Canada'] * 5,
    'Reviewer Name': ['John', 'Jane', 'Bob', 'Alice', 'Charlie']
}
df = pd.DataFrame(dummy_data)

print("Original data:")
print(df.head())

# Clean text
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return text

df['Review Text'] = df['Review Text'].apply(clean_text)
df['Title'] = df['Title'].apply(clean_text)

print("\nAfter cleaning:")
print(df[['Title', 'Review Text']].head())

# Save raw reviews
df.to_csv('raw_reviews.csv', index=False)
print("\nSaved raw_reviews.csv")

# Preprocess for sentiment
def preprocess_text(text):
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and word.isalpha()]
    return ' '.join(tokens)

df['Processed Text'] = df['Review Text'].apply(preprocess_text)

# Sentiment classification
def get_sentiment(text):
    scores = analyzer.polarity_scores(text)
    if scores['compound'] >= 0.05:
        return 'Positive'
    elif scores['compound'] <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['Sentiment'] = df['Processed Text'].apply(get_sentiment)

print("\nSentiment analysis results:")
print(df[['Review Text', 'Sentiment']].head())

# Save final
df.to_csv('final_reviews_with_sentiment.csv', index=False)
print("\nSaved final_reviews_with_sentiment.csv")

# Visualizations
sentiment_counts = df['Sentiment'].value_counts()
plt.figure(figsize=(8, 6))
plt.bar(sentiment_counts.index, sentiment_counts.values)
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.savefig('sentiment_distribution.png')
plt.show()

# Top keywords
positive_reviews = df[df['Sentiment'] == 'Positive']['Processed Text']
positive_words = ' '.join(positive_reviews).split()
positive_counter = Counter(positive_words)
top_positive = positive_counter.most_common(5)

negative_reviews = df[df['Sentiment'] == 'Negative']['Processed Text']
negative_words = ' '.join(negative_reviews).split()
negative_counter = Counter(negative_words)
top_negative = negative_counter.most_common(5)

print(f"\nTop positive keywords: {top_positive}")
print(f"Top negative keywords: {top_negative}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
ax1.bar([word for word, _ in top_positive], [count for _, count in top_positive])
ax1.set_title('Top Positive Keywords')
ax1.tick_params(axis='x', rotation=45)

ax2.bar([word for word, _ in top_negative], [count for _, count in top_negative])
ax2.set_title('Top Negative Keywords')
ax2.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('keyword_analysis.png')
plt.show()

print("\nTesting completed successfully!")
print("- Scraping: Simulated with dummy data")
print("- Data cleaning: Text cleaned and saved")
print("- Sentiment analysis: VADER applied, sentiments classified")
print("- Visualizations: Plots generated and saved")
print("- Files saved: raw_reviews.csv, final_reviews_with_sentiment.csv, sentiment_distribution.png, keyword_analysis.png")
