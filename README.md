# Product Review Sentiment Analysis & Visualization

Sentiment analysis on ~3,150 real Amazon Alexa customer reviews using VADER, with the results validated against the dataset's genuine 1-5 star ratings. Built in a single, reproducible Jupyter Notebook.

## Overview

Customer reviews are a rich but unstructured signal about product strengths and weaknesses. This project turns that free text into a structured, interpretable view of customer sentiment. It loads a public dataset of Amazon Alexa device reviews, cleans and preprocesses the text, classifies each review as positive, neutral, or negative using VADER, and then checks those classifications against the real star ratings that shipped with the data. Finally, it surfaces the language driving each sentiment class and presents the findings through five visualizations.

A deliberate design choice throughout is honesty about the data: every field used (review text, star rating, review date) is original to the source dataset, so no synthetic values are introduced anywhere in the analysis.

## Dataset

The [Amazon Alexa reviews dataset](https://github.com/sharmaroshan/Amazon-Alexa-Reviews) contains roughly 3,150 customer reviews of Alexa devices (Echo, Echo Dot, Firestick, and similar). Each record includes:

| Field | Description |
|-------|-------------|
| `verified_reviews` | The free-text review written by the customer |
| `rating` | Star rating from 1 to 5 |
| `date` | Date the review was submitted |
| `variation` | Product variant (e.g. Charcoal Fabric, Walnut Finish) |
| `feedback` | Binary flag: 1 = positive, 0 = negative |

The notebook loads this file directly from its public GitHub mirror at runtime, so no manual download is required.

## Pipeline

1. **Acquire** the dataset from its public URL, with a local fallback.
2. **Clean and preprocess** the review text: lowercasing, URL and punctuation removal, digit stripping, stopword removal (with negation words deliberately preserved), and tokenization. Two text versions are kept: a cleaned version for keyword analysis, and the raw text for VADER (which relies on casing, punctuation, and negation).
3. **Score sentiment** with VADER, mapping the compound score to three classes using the standard thresholds (>= 0.05 positive, <= -0.05 negative, otherwise neutral).
4. **Validate** the scores against the real 1-5 star ratings and the feedback flag.
5. **Analyze** the overall sentiment distribution and extract the top positive and negative keywords via frequency analysis.
6. **Visualize** the results.

## Visualizations

The notebook produces five figures:

1. **Sentiment distribution** — a bar chart of positive / neutral / negative counts.
2. **Sentiment over time** — the weekly share of each sentiment class across the collection window, using the dataset's real review dates.
3. **Rating vs. sentiment** — a paired chart showing the average VADER compound score per star rating alongside the sentiment mix within each rating.
4. **Word clouds** — separate clouds for positive and negative reviews.
5. **Top keywords** — horizontal bar charts of the most frequent positive and negative terms.

## Key results

- **VADER tracks the full rating scale.** The mean VADER compound score rises monotonically across the star ratings, from -0.04 at 1 star to 0.64 at 5 stars. This shows the scoring is sensitive to the entire gradient of sentiment, not just the extremes.
- **Strong agreement with star ratings.** Treating 4-5 star reviews as a positive ground truth, VADER's positive label agrees with them in 85.1% of cases.
- **Interpretable keywords.** Positive reviews cluster on words like *love, great, easy, music,* and *sound*. Negative reviews are led by *not*, followed by concrete terms like *alarm, screen, time,* and *work*, pointing to specific pain points rather than blanket dissatisfaction.

## Tech stack

- **Language:** Python 3
- **NLP:** NLTK, VADER (`vaderSentiment`)
- **Data:** pandas
- **Visualization:** Matplotlib, Seaborn, WordCloud

## Running the notebook

Install the dependencies:
pip install nltk vaderSentiment wordcloud matplotlib seaborn pandas

Then open the notebook and run all cells top to bottom:
jupyter notebook Product_Review_Sentiment_Analysis.ipynb

The first cell downloads the required NLTK data (stopwords, punkt, vader_lexicon) automatically, and the dataset is fetched from its public URL at runtime, so no manual setup is needed. An internet connection is required on the first run.

## Reproducibility

All steps involving randomness are governed by a fixed seed (`RANDOM_SEED = 42`), most notably the word-cloud layout. Running the notebook from top to bottom produces identical numbers and figures every time.

## Limitations

- VADER is lexicon-based, so it can miss sarcasm, irony, and product-specific slang that a supervised model might catch.
- The dataset is dominated by 5-star reviews, leaving the negative and neutral classes comparatively small; conclusions about negative sentiment rest on fewer examples.
- All reviews concern a single product line (Alexa devices), so the surfaced keywords are category-specific and may not generalize.
