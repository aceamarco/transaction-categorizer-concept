# Transaction Categorizer - Concept Project

A proof-of-concept machine learning application that demonstrates automatic bank transaction categorization using HuggingFace Transformers and K-Nearest Neighbors (KNN) classification.

![Transaction Categorizer Demo](concept_banking_categorizer_demo.gif)

![Transaction Categorizer Interface](concept_banking_categorizer.png)

## 🎯 Concept Overview

This project explores the feasibility of using modern NLP techniques for financial transaction categorization. Key concepts demonstrated:

- **Text Embedding Approach**: Uses sentence transformers to convert transaction descriptions into meaningful vectors
- **Hybrid Classification**: Combines text embeddings with numerical features (amount) for classification
- **Confidence Scoring**: Provides probability distributions to show model uncertainty
- **Interactive Demo**: Web interface to test the concept with real-time predictions
- **8 Transaction Categories**: Groceries, Restaurants, Gas, Entertainment, Shopping, Healthcare, Transportation, Utilities

## 🛠️ Technical Stack

- **Backend**: Flask (Python)
- **ML Pipeline**:
  - HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`)
  - Scikit-learn KNN Classifier
  - Custom embedding pipeline
- **Frontend**: HTML5, CSS3, JavaScript
- **Data**: Synthetic transaction dataset with realistic patterns

## 🧪 Research Approach

This concept explores several ML techniques:

1. **Text Embedding**: Tests how well pre-trained sentence transformers capture transaction semantics
2. **Feature Fusion**: Experiments with combining text embeddings and numerical features
3. **Similarity-Based Classification**: Uses KNN to leverage semantic similarity for categorization
4. **Uncertainty Quantification**: Demonstrates confidence scoring for model interpretability

## 🏃‍♂️ Quick Start

### Prerequisites

- Python 3.8+
- pip

### Installation

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd transaction-categorizer-concept
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**

   ```bash
   python app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:5000`

## 🎯 Usage

### Visual Demo

![Transaction Categorizer Demo](concept_banking_categorizer_demo.gif)

### Step-by-Step Guide

1. **Enter Transaction Details**:

   - Input merchant/description (e.g., "Trader Joe's", "Amazon.com")
   - Enter transaction amount

2. **Get AI Prediction**:

   - Click "Categorize Transaction"
   - View predicted category with confidence score
   - See probability distribution across all categories

3. **Try Examples**:
   - Click on demo transactions to auto-fill the form
   - Test with various merchant types and amounts

## 📊 Concept Validation

This proof-of-concept uses synthetic data to test the approach:

- **8 Categories**: Groceries, Restaurants, Gas, Entertainment, Shopping, Healthcare, Transportation, Utilities
- **1,130+ Synthetic Transactions**: Generated with realistic merchant names and amount patterns
- **Concept Validation**: Demonstrates the feasibility of the text embedding + KNN approach

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
