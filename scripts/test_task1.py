# Test script for Task 1 scraping
import pandas as pd
import time
import random
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

def scrape_reviews(url, num_reviews=5):  # Reduced to 5 for testing
    print("Starting Chrome driver...")
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    print("Driver started successfully")

    reviews = []
    review_id = 1

    try:
        print(f"Loading URL: {url}")
        driver.get(url)
        time.sleep(random.uniform(2, 5))
        print("Page loaded, waiting for reviews...")

        # Try different selectors for reviews
        try:
            WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.CLASS_NAME, 'review-item')))
            review_elements = driver.find_elements(By.CLASS_NAME, 'review-item')
            print(f"Found {len(review_elements)} review-item elements")
        except:
            try:
                review_elements = driver.find_elements(By.CSS_SELECTOR, '[data-automation="review"]')
                print(f"Found {len(review_elements)} review elements with data-automation")
            except:
                review_elements = driver.find_elements(By.CLASS_NAME, 'review')
                print(f"Found {len(review_elements)} review elements")

        print(f"Processing up to {min(num_reviews, len(review_elements))} reviews")

        for i, elem in enumerate(review_elements[:num_reviews]):
            try:
                print(f"Processing review {i+1}")
                # Try different selectors
                try:
                    title = elem.find_element(By.CLASS_NAME, 'review-title').text.strip()
                except:
                    title = elem.find_element(By.CSS_SELECTOR, 'h3').text.strip() if elem.find_elements(By.CSS_SELECTOR, 'h3') else 'No title'

                try:
                    review_text = elem.find_element(By.CLASS_NAME, 'review-content').text.strip()
                except:
                    review_text = elem.find_element(By.CSS_SELECTOR, 'p').text.strip() if elem.find_elements(By.CSS_SELECTOR, 'p') else 'No content'

                try:
                    date = elem.find_element(By.CLASS_NAME, 'review-date').text.strip()
                except:
                    date = 'Unknown'

                try:
                    rating_elem = elem.find_element(By.CLASS_NAME, 'rating-stars')
                    rating = int(rating_elem.get_attribute('aria-label').split()[0])
                except:
                    rating = 5  # Default

                try:
                    reviewer_name = elem.find_element(By.CLASS_NAME, 'reviewer-name').text.strip()
                except:
                    reviewer_name = 'Anonymous'

                reviews.append({
                    'Primary Key': review_id,
                    'Title': title,
                    'Review Text': review_text,
                    'Date': date,
                    'Rating': rating,
                    'Source': 'Best Buy Canada',
                    'Reviewer Name': reviewer_name
                })
                review_id += 1
                print(f"Successfully extracted review {i+1}")
            except Exception as e:
                print(f"Error extracting review {i+1}: {e}")
                continue

    except Exception as e:
        print(f"Error loading page: {e}")
    finally:
        driver.quit()
        print("Driver closed")

    return pd.DataFrame(reviews)

# Test URL
url = 'https://www.bestbuy.ca/en-ca/product/samsung-55-class-4k-uhd-smart-t-v-un55tu7000fxzc/14990028/reviews'
print("Starting test scrape...")
df = scrape_reviews(url, 5)
print(f"Scraped {len(df)} reviews")
if len(df) > 0:
    print("Sample review:")
    print(df.iloc[0])
    df.to_csv('test_raw_reviews.csv', index=False)
    print("Saved to test_raw_reviews.csv")
else:
    print("No reviews scraped. Site structure may have changed.")
    # Create dummy data for testing sentiment
    dummy_data = {
        'Primary Key': [1, 2],
        'Title': ['Great TV', 'Poor quality'],
        'Review Text': ['This TV is amazing with great picture quality.', 'The TV broke after a week, very disappointed.'],
        'Date': ['2023-01-01', '2023-01-02'],
        'Rating': [5, 1],
        'Source': ['Best Buy Canada', 'Best Buy Canada'],
        'Reviewer Name': ['John', 'Jane']
    }
    df = pd.DataFrame(dummy_data)
    df.to_csv('test_raw_reviews.csv', index=False)
    print("Created dummy data for testing")
