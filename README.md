# GRU Sentiment Analysis API

## Project Overview

A sentiment analysis API built using a Gated Recurrent Unit (GRU) neural network. The model is trained on the IMDB movie review dataset to classify reviews as either POSITIVE or NEGATIVE.

The trained model is integrated with FastAPI to provide sentiment predictions through HTTP requests.

## Technologies Used

- Python 3.9.6
- PyTorch
- FastAPI
- Uvicorn
- Pydantic
- JSON

## Dataset

- **Dataset:** IMDB Movie Reviews
- **Total Reviews:** 50,000
- **Classes:** Positive and Negative
- **Vocabulary Size:** 10,000 most frequent words
- **Maximum Sequence Length:** 200 tokens

## Model Architecture

The project uses a GRU-based neural network for binary sentiment classification.

| Component | Configuration |
|---|---|
| Embedding Dimension | 100 |
| Hidden Size | 64 |
| GRU Layers | 1 |
| Maximum Sequence Length | 200 |
| Output | 1 logit |
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |
| Prediction Threshold | 0.5 |

The model produces a logit, which is converted into a probability using the sigmoid function. A threshold of 0.5 determines the predicted sentiment.

## Text Preprocessing

The same preprocessing approach used during model training is applied to new reviews.

1. Convert text to lowercase.
2. Remove HTML tags.
3. Extract words using regular expressions.
4. Convert words into numerical IDs using the saved vocabulary.
5. Replace unknown words with the `<UNK>` token (ID: 1).
6. Pad sequences using the `<PAD>` token (ID: 0).
7. Truncate sequences to the maximum length of 200 tokens.

The API reuses the vocabulary and configuration saved during training.

## Project Structure

```text
sentiment analysis/
│
├── artifacts/
│   ├── gru_model.pt
│   ├── word2idx.json
│   └── config.json
│
├── main.py
├── model.py
├── predictor.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Model Artifacts

The following files are saved from the training process:

| File | Purpose |
|---|---|
| `gru_model.pt` | Trained GRU model weights |
| `word2idx.json` | Vocabulary mapping words to numerical IDs |
| `config.json` | Model configuration, including vocabulary size and sequence length |

These artifacts allow the API to load the trained model without retraining.

## API Endpoints

The FastAPI application provides three endpoints.

### 1. GET `/`

Returns the API name and description.

**Example Response:**

```json
{
  "name": "GRU Sentiment Analysis API",
  "description": "Predicts whether a movie review is positive or negative."
}
```

### 2. GET `/health`

Checks whether the API is running.

**Example Response:**

```json
{
  "status": "healthy"
}
```

### 3. POST `/predict`

Accepts a movie review and returns its predicted sentiment and probability.

**Request Body:**

```json
{
  "text": "This movie was absolutely amazing!"
}
```

**Example Response:**

```json
{
  "label": "POSITIVE",
  "probability": 0.650973379611969
}
```

The probability represents the confidence associated with the predicted label.

## Installation and Setup

### Prerequisites

- Python 3.9 or later
- Visual Studio Code
- Python extension for VS Code

### 1. Clone the Repository

```bash
git clone https://github.com/Ridwanul-hoque/sentiment-analysis
```

### 2. Open the Project in VS Code

Open the project folder in Visual Studio Code.

Open the integrated terminal:

**Terminal → New Terminal**

### 3. Install Dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 4. Start the API Server

```bash
fastapi dev main.py
```

If the FastAPI command is not available in your macOS terminal PATH, use the executable installed in your Python scripts directory:

```bash
"$HOME/Library/Python/3.9/bin/fastapi" dev main.py
```

### 5. Access the API

Once the server starts, access:

- API Root: http://127.0.0.1:8000/
- Health Check: http://127.0.0.1:8000/health
- Swagger Documentation: http://127.0.0.1:8000/docs

## Testing and Results

The API was tested using the interactive Swagger UI provided by FastAPI.

| Test | Input / Action | Result |
|---|---|---|
| GET `/` | Access API root | Successful |
| GET `/health` | Check server status | Successful |
| POST `/predict` | Positive movie review | POSITIVE |
| POST `/predict` | Negative movie review | NEGATIVE |

Both positive and negative sentiment predictions were successfully tested.

The API returned HTTP 200 responses for successful prediction requests.

## Implementation Details

- The trained GRU model is loaded when the API starts.
- Model weights are loaded using PyTorch's `load_state_dict`.
- Model loading uses CPU mapping.
- The model is set to evaluation mode using `model.eval()`.
- Predictions use `torch.inference_mode()`.
- The model and vocabulary are loaded once rather than reloaded for every request.
- The API validates incoming review text using Pydantic.
- Invalid or empty review content is handled with an appropriate HTTP error response.


## Swagger Screenshot
<img width="705" height="284" alt="Screenshot 2026-12-23 at 7 46 49 PM" src="https://github.com/user-attachments/assets/ec359ddb-e6a4-49e2-8b59-812c693b5af6" />
<img width="974" height="940" alt="Screenshot 2026-12-23 at 7 49 06 PM" src="https://github.com/user-attachments/assets/47c46c0f-23ff-4caf-aff6-57dc04cc9f0d" />
<img width="957" height="945" alt="Screenshot 2026-12-23 at 7 49 29 PM" src="https://github.com/user-attachments/assets/0a27f71f-527e-43a0-9023-39f0bed625ca" />

---

**Project:** GRU Sentiment Analysis API  
**Model:** GRU Sentiment Classifier trained on the IMDB Movie Review Dataset  
**Framework:** FastAPI and PyTorch
