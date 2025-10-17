# Transaction Categorizer - ML Demo

A sophisticated machine learning web application that automatically categorizes bank transactions using HuggingFace Transformers and K-Nearest Neighbors (KNN) classification.

## 🚀 Features

- **AI-Powered Classification**: Uses state-of-the-art sentence transformers to understand transaction descriptions
- **Real-time Predictions**: Instant categorization with confidence scores
- **Modern Web Interface**: Beautiful, responsive UI with interactive examples
- **Multiple Categories**: Supports 8 transaction categories (Groceries, Restaurants, Gas, Entertainment, Shopping, Healthcare, Transportation, Utilities)
- **Confidence Visualization**: Shows prediction probabilities for all categories

## 🛠️ Technical Stack

- **Backend**: Flask (Python)
- **ML Pipeline**:
  - HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`)
  - Scikit-learn KNN Classifier
  - Custom embedding pipeline
- **Frontend**: HTML5, CSS3, JavaScript
- **Data**: Synthetic transaction dataset with realistic patterns

## 📊 Machine Learning Approach

1. **Text Embedding**: Transaction descriptions are converted to dense vector representations using pre-trained sentence transformers
2. **Feature Combination**: Text embeddings are combined with numerical amount features
3. **Classification**: K-Nearest Neighbors algorithm classifies transactions based on similarity to training examples
4. **Confidence Scoring**: Provides probability distributions across all categories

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

## 📈 Model Performance

The model is trained on a synthetic dataset with the following characteristics:

- **8 Categories**: Groceries, Restaurants, Gas, Entertainment, Shopping, Healthcare, Transportation, Utilities
- **1,130+ Transactions**: Realistic merchant names and amount ranges
- **High Accuracy**: Achieves strong performance on test data

## 🔧 API Endpoints

- `GET /` - Main web interface
- `POST /predict` - Categorize a transaction
- `GET /model_info` - Get model statistics and sample predictions

### Example API Usage

```python
import requests

# Categorize a transaction
response = requests.post('http://localhost:5000/predict',
                        json={'description': 'Trader Joe\'s', 'amount': 23.17})
result = response.json()
print(f"Category: {result['category']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 🎨 UI Features

- **Responsive Design**: Works on desktop, tablet, and mobile
- **Interactive Examples**: Click-to-fill demo transactions
- **Real-time Feedback**: Loading states and error handling
- **Visual Confidence**: Progress bars and probability distributions
- **Modern Styling**: Gradient backgrounds and smooth animations

## 🧠 Machine Learning Details

### Data Preprocessing

- Text normalization and embedding generation
- Numerical feature scaling
- Train/test split with stratification

### Model Architecture

```python
Pipeline([
    ('embed', DescriptionEmbedder()),           # Text → Dense vectors
    ('knn', KNeighborsClassifier(n_neighbors=3)) # Similarity-based classification
])
```

### Embedding Model

- **Model**: `all-MiniLM-L6-v2` from Sentence Transformers
- **Dimensions**: 384-dimensional embeddings
- **Performance**: Optimized for speed and accuracy

## 📁 Project Structure

```
transaction-categorizer-concept/
├── app.py                          # Flask web application
├── templates/
│   └── index.html                  # Frontend interface
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── transaction_categorization_using_huggingface_transformers_and_knn.py  # Original notebook
```

## 🚀 Deployment

This application is designed for local development and portfolio demonstration. For production deployment, consider:

- Using a production WSGI server (Gunicorn)
- Environment variable configuration
- Database integration for persistent storage
- Model versioning and A/B testing

## 🎓 Learning Outcomes

This project demonstrates:

- **ML Pipeline Design**: End-to-end machine learning workflows
- **Text Processing**: Advanced NLP with transformer models
- **Web Development**: Full-stack application development
- **Data Engineering**: Synthetic data generation and preprocessing
- **UI/UX Design**: Modern, responsive web interfaces

## 📝 License

This project is for educational and portfolio purposes.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements!

---

**Built with ❤️ for Machine Learning Portfolio**
