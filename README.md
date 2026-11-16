# E-Commerce Personalized Product Recommendation System

An experimental e-commerce recommendation system that compares **Popularity-Based Recommendation**, **Item-Based Collaborative Filtering using Cosine Similarity**, and **Adjusted Cosine Similarity** on the Amazon Reviews'23 Video Games dataset.

## Overview

E-commerce platforms contain large product catalogs, making it difficult for users to discover products relevant to their interests. Personalized recommendation systems help address this problem by analyzing historical user-item interactions and identifying potentially relevant products.

This project implements and experimentally evaluates three recommendation approaches to investigate whether item-based collaborative filtering with Adjusted Cosine Similarity provides better recommendation quality than conventional Cosine Similarity and a popularity-based baseline.

The project includes a Python recommendation engine, a FastAPI backend, and a React-based web interface for exploring recommendations and comparing model performance.

## Research Objective

**Research question:** Does item-based collaborative filtering using Adjusted Cosine Similarity produce more accurate and relevant recommendations than conventional Cosine Similarity and popularity-based recommendations?

### Algorithms Compared

1. **Popularity-Based Recommendation:** Recommends products based on their interaction counts in the training dataset. This serves as the baseline model.
2. **Item-Based Collaborative Filtering with Cosine Similarity:** Measures similarity between products using their user-rating vectors.
3. **Item-Based Collaborative Filtering with Adjusted Cosine Similarity:** Adjusts ratings by subtracting each user's average rating before calculating item similarities, helping account for differences in individual rating behaviour.

### Prediction Formula

The item-based collaborative filtering models estimate a user's rating for an unseen item using:

\[
\hat r_{u,i}=\bar r_u+
\frac{\sum_{j\in I_u}s_{ij}(r_{u,j}-\bar r_u)}
{\lambda+\sum_{j\in I_u}|s_{ij}|}
\]

Where:

- \(\hat r_{u,i}\): Predicted rating for user \(u\) and item \(i\).
- \(\bar r_u\): Average rating given by user \(u\).
- \(s_{ij}\): Similarity between items \(i\) and \(j\).
- \(r_{u,j}\): Rating given by user \(u\) to item \(j\).
- \(\lambda\): Regularization parameter.

Predicted ratings are constrained to the range of 1–5.

## Dataset

**Amazon Reviews'23 – Video Games (5-Core)**

Source: https://amazon-reviews-2023.github.io/data_processing/5core.html

The dataset contains user reviews and ratings for video game products. The project uses the following fields:

- `user_id`: Unique user identifier.
- `parent_asin`: Product identifier.
- `rating`: User-provided product rating.
- `timestamp`: Review timestamp.

### Dataset Statistics

| Split | Interactions | Users | Products |
|---|---:|---:|---:|
| Training | 736,827 | 91,562 | 22,976 |
| Validation | 34,510 | 15,655 | 7,620 |
| Test | 43,249 | 13,963 | 7,671 |

The training user-item matrix has a density of approximately 0.035%, indicating a highly sparse recommendation environment.

The dataset uses chronological training, validation, and test splits.

## Evaluation Methodology

The models are evaluated using a top-10 recommendation setting (\(K=10\)).

Only warm-start test interactions are included in the ranking evaluation. An item is considered relevant when its observed rating is at least 4.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision@10 | Proportion of recommended items that are relevant. |
| Recall@10 | Proportion of relevant items retrieved in the top 10. |
| F1@10 | Harmonic mean of Precision@10 and Recall@10. |
| NDCG@10 | Measures ranking quality by considering the positions of relevant recommendations. |

Metrics are macro-averaged across evaluated users.

## Experimental Results

### Test Set Results

All three approaches were evaluated using the same test split and top-10 recommendation setting.

| Model | Precision@10 | Recall@10 | F1@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.001749 | 0.009647 | 0.002727 | 0.005450 |
| Cosine Similarity | **0.001994** | **0.010417** | **0.003087** | **0.006118** |
| Adjusted Cosine | 0.000959 | 0.004750 | 0.001494 | 0.002700 |

### Observations

- Conventional Cosine Similarity achieved the best performance across all four ranking metrics.
- Cosine Similarity outperformed the popularity baseline on the evaluated ranking metrics.
- Adjusted Cosine Similarity did not outperform conventional Cosine Similarity in this experiment.
- The collaborative filtering approaches achieved substantially greater catalog coverage than the popularity baseline.

**Research conclusion:** Under the dataset, implementation, and evaluation settings used in this experiment, conventional Cosine Similarity performed better than both Adjusted Cosine Similarity and the popularity baseline. The results do not establish that Adjusted Cosine Similarity is universally inferior; they describe its performance in this particular experimental setting.

## Technology Stack

### Machine Learning and Backend
- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- FastAPI
- Uvicorn

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS

### Data and Model Storage
- CSV
- JSON
- NumPy arrays
- SciPy sparse matrices

## Project Structure

```text
ecommerce-recommender/
│
├── backend/
│   ├── services/
│   │   └── recommendation_service.py
│   ├── config.py
│   ├── main.py
│   ├── model_loader.py
│   └── schemas.py
│
├── data/
│   └── processed/
│       ├── models/
│       ├── user_item_matrix.npz
│       ├── user_mapping.json
│       ├── item_mapping.json
│       ├── product_metadata.json
│       ├── valid_mapped.csv
│       └── test_mapped.csv
│
├── frontend/
│   └── src/
│       ├── components/
│       ├── services/
│       ├── App.tsx
│       └── main.tsx
│
├── reports/
│   ├── test_evaluation.json
│   ├── test_metrics.csv
│   ├── valid_evaluation.json
│   └── valid_metrics.csv
│
├── src/
│   ├── data/
│   ├── evaluation/
│   └── recommender/
│
├── tests/
├── diagnose_contributions.py
├── diagnose_multiple_users.py
├── diagnose_predictions.py
├── get_demo_users.py
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tejaxpatil/ecommerce-recommender.git
cd ecommerce-recommender
```

### 2. Create a Python virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI backend

From the project root:

```bash
uvicorn backend.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the React frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend welcome endpoint. |
| GET | `/health` | Checks backend health. |
| GET | `/recommend/{user_id}` | Generates personalized recommendations. |
| GET | `/evaluation` | Retrieves evaluation results. |

### Recommendation Example

```http
GET /recommend/AE2252DKW4XJIZP5QPFMQVJBVRTA?method=cosine&n=10
```

Supported recommendation methods:

- `popularity`
- `cosine`
- `adjusted_cosine`

Evaluation example:

```http
GET /evaluation?split=test
```

## Web Application

The React interface provides:

- Personalized product recommendation cards.
- Product information and images.
- Model-based predicted rating scores.
- Popularity-based interaction counts.
- Side-by-side comparison of recommendation approaches.
- Evaluation metrics and research insights.

## Reproducibility Notes

The repository includes processed data, trained similarity matrices, mappings, and evaluation reports to support running the application without downloading the raw dataset again.

Raw dataset files are excluded from GitHub to avoid committing large source files. Reproducing the complete preprocessing and training pipeline requires obtaining the original dataset from the Amazon Reviews'23 source and following the preprocessing scripts in `src/data/`.

The evaluation results in this README correspond to the reported experiment configuration:

- Similarity neighbours: 50
- Prediction regularization: 1.0
- Relevance threshold: rating ≥ 4
- Recommendation cutoff: 10
- Evaluation: warm-start users and items

## Limitations

- Cold-start users and products are excluded from the reported ranking evaluation.
- The experiment uses historical review ratings rather than explicit purchase transaction logs.
- The absolute ranking metric values are low, indicating substantial scope for improvement.
- The evaluation is offline and does not measure real-world user engagement or conversion.
- The results are specific to the selected dataset, models, and experimental configuration.

## Future Enhancements

- Explore hybrid recommendation approaches.
- Investigate matrix factorization and neural recommendation models.
- Improve recommendations for cold-start users and products.
- Incorporate additional product and user features.
- Explore more comprehensive ranking and diversity metrics.
- Evaluate recommendations through online user interaction studies.

## References

1. Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). *Item-Based Collaborative Filtering Recommendation Algorithms*. Proceedings of the 10th International Conference on World Wide Web. https://doi.org/10.1145/371920.372071

2. Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). *Evaluating Collaborative Filtering Recommender Systems*. ACM Transactions on Information Systems, 22(1). https://doi.org/10.1145/963770.963772

3. Hou, Y. et al. (2024). *Bridging Language and Items for Retrieval and Recommendation: A Dataset and Benchmark*. Amazon Reviews'23. https://arxiv.org/abs/2403.03952

---

**Developed as an academic research project on E-Commerce Personalized Product Recommendation Systems.**
