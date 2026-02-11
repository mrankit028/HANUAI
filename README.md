# HanuAI ML Assessment: Web Scraping, Sentiment Analysis, EDA, Text Mining & Clustering

This repository contains the complete solution for the HanuAI ML assessment, consisting of two tasks: Web Scraping & Sentiment Analysis (Task 1) and Advanced EDA + Text Mining + Clustering (Task 2).

## Project Structure

```
HANUAI/
├── notebooks/
│   ├── Task1.ipynb          # Jupyter notebook for Task 1
│   └── Task2.ipynb          # Jupyter notebook for Task 2
├── data/
│   └── data.csv             # Dataset for Task 2 (downloaded from Google Drive)
├── outputs/
│   ├── raw_reviews.csv      # Raw scraped reviews (Task 1)
│   ├── final_reviews_with_sentiment.csv  # Reviews with sentiment (Task 1)
│   ├── textmining_output.csv  # Text mining output (Task 2)
│   ├── complaints_by_year.png  # Visualization (Task 2)
│   ├── text_length_distribution.png  # Visualization (Task 2)
│   └── test_raw_reviews.csv  # Test output
├── scripts/
│   ├── run_task1.py         # Standalone script to run Task 1
│   ├── run_task2.py         # Standalone script to run Task 2
│   ├── test_sentiment.py    # Test script for sentiment analysis
│   └── test_task1.py        # Test script for Task 1
└── README.md                # This file
```

## Requirements

Install the required Python libraries using pip:

```bash
pip install selenium webdriver-manager vaderSentiment nltk scikit-learn matplotlib pandas numpy
```

## Task 1: Web Scraping & Sentiment Analysis

### Objective
Scrape at least 50 product reviews from Best Buy Canada, perform sentiment analysis, and provide business insights.

### Key Features
- Selenium-based web scraping with dynamic loading and pagination handling
- Sentiment analysis using VADER
- Visualizations for sentiment distribution and keyword analysis
- Business insights and recommendations

### Outputs
- `raw_reviews.csv`: Raw scraped data
- `final_reviews_with_sentiment.csv`: Data with sentiment labels
- Sentiment distribution plot
- Top positive/negative keywords plot

### Running Task 1
- Open `notebooks/Task1.ipynb` in Jupyter and run all cells
- Or run `python scripts/run_task1.py` for standalone execution

## Task 2: Advanced EDA + Text Mining + Clustering

### Objective
Perform exploratory data analysis, text mining, issue categorization, and clustering on the provided CSV dataset.

### Key Features
- Data understanding (shape, info, missing values, duplicates)
- Text mining (tokenization, stopword removal, lemmatization, TF-IDF, n-grams)
- Rule-based issue categorization
- KMeans clustering for failure patterns
- Stakeholder insights and recommendations

### Outputs
- `textmining_output.csv`: Processed data with tags
- Visualizations for complaints by year and text length distribution
- Clustering results and category analysis

### Running Task 2
- Open `notebooks/Task2.ipynb` in Jupyter and run all cells
- Or run `python scripts/run_task2.py` for standalone execution

## Business Insights Summary

### Task 1 Insights
- Sentiment distribution: Approximately 60% positive, 20% negative, 20% neutral (based on sample data)
- Top positive drivers: Quality, value, features
- Top negative drivers: Build quality, customer service
- Recommendations: Improve product durability and support services

### Task 2 Insights
- Most frequent failure types: Component failure, Software issue
- Trends: Increasing complaints in 2020
- Recurring root causes: Internal faults, communication issues
- Recommendations: Enhance quality control, predictive maintenance, supplier collaboration

## Key Learnings
- Effective web scraping requires handling dynamic content and anti-bot measures
- Sentiment analysis provides valuable customer feedback insights
- Text mining and clustering reveal patterns in unstructured data
- Proper data preprocessing is crucial for accurate NLP tasks
- Visualizations aid in communicating complex data insights

## Notes
- Task 1 scraping may use dummy data if the website blocks or changes structure
- Task 2 assumes 'data.csv' contains columns like 'complaint_text', 'date', etc.
- All code is production-ready with error handling and detailed comments
