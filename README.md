# NLP Text Analysis Project

This repository contains a Natural Language Processing project focused on analyzing cosmetics and beauty product reviews.

##  dtaProject Overview

This project focuses on analyzing cosmetics and beauty product reviews to build text processing pipelines and classification models using natural language processing techniques.

## Project Structure

```
├── data/
│   ├── cosmetics_beauty_products_reviews.csv  # Main dataset (~161,200 reviews)
│   ├── stopwords_en.txt                      # English stopwords list
│   ├── task1.ipynb                          # Notebook for Task 1 (text preprocessing)
│   └── task2_3.ipynb                        # Notebook for Tasks 2&3 (features & classification)
```

## Core Tasks

### Task 1: Basic Text Pre-processing

- Extract information about reviews and perform preprocessing
- Tokenize, clean text (lowercase, remove punctuation), remove stopwords
- Remove words with length < 2 and words appearing only once
- Build vocabulary and save as `vocab.txt`

### Task 2: Feature Representations

- Generate different feature representations for reviews:
  - **Bag-of-words model**: Count vectors based on vocabulary from Task 1
  - **Word embeddings**: Using FastText, GoogleNews300, or Word2Vec
  - **TF-IDF**: Weighted and unweighted vector representations

### Task 3: Classification

- Build ML models to predict purchasing behavior (`is_a_buyer` field)
- Compare different feature representations and models
- Conduct experiments with cross-validation
- Analyze model performance

## Data Schema

The main dataset (`cosmetics_beauty_products_reviews.csv`) contains:

- `product_id`, `brand_name`, `review_id`, `review_title`, `review_text`
- `author`, `review_date`, `review_rating`, `is_a_buyer` (target variable)
- `product_title`, `price`, `avg_product_rating`, `product_rating_count`
- `product_tags`, `product_url`

## Development Environment

- **Python 3** with Jupyter notebook
- **Required libraries**: pandas, re, numpy, scikit-learn
- **ML libraries**: For feature extraction and classification (TF-IDF, embeddings, logistic regression, etc.)

## Output Format Requirements

All output files must follow exact specifications:

- **vocab.txt**: `word_string:word_integer:index_value` (one per line)
- **Vector files**: Sparse format with review indices and feature representations
- Files must be generated from code and match expected format exactly

## Implementation Notes

- Work only on `review_text` field for Tasks 2&3 (ignore `review_title`)
- Use vocabulary from Task 1 for all subsequent feature generation
- Follow cross-validation for model evaluation
- Ensure notebooks run from start to finish without errors
- Include proper comments and documentation

## Expected Outputs

- Jupyter notebooks with complete analysis
- Generated files: vocab.txt, count_vectors.txt, unweighted_vectors.txt, weighted_vectors.txt

## Key Development Notes

- The dataset is large (~21MB), so consider memory-efficient processing
- Text preprocessing order matters for reproducible results
- Stopwords are provided in `stopwords_en.txt`
- Template notebooks provide structure but need complete implementation
- Focus on following NLP best practices and clear documentation

