# Wine Quality Prediction API

A machine learning API that predicts the quality of white wine from its physicochemical properties. Built with scikit-learn and served with FastAPI, fully containerized with Docker.

## Overview

This project trains several classifiers on the UCI White Wine Quality dataset and exposes the best-performing model as a REST API.

- **Dataset:** 4,898 samples, 11 physicochemical features
- **Task:** Multi-class classification (bad / average / good)
- **Best model:** Random Forest Classifier (saved as best_model.pkl)
- **API:** FastAPI + Uvicorn
- **Deployment:** Docker

## Project Structure

    wine_ml_project/
    |-- main.py                  # FastAPI application
    |-- best_model.pkl           # Trained model (scikit-learn 1.1.3)
    |-- requirements.txt         # Python dependencies
    |-- Dockerfile               # Container definition
    |-- .dockerignore
    |-- .gitignore
    `-- README.md

## Features

The model uses 11 input features:

| Feature | Description | Unit |
|---|---|---|
| fixed_acidity | Titratable acidity | g/L |
| volatile_acidity | Acetic acid content | g/L |
| citric_acid | Citric acid | g/L |
| residual_sugar | Residual sugar | g/L |
| chlorides | Sodium chloride | g/L |
| free_sulfur_dioxide | Free SO2 | mg/L |
| total_sulfur_dioxide | Total SO2 | mg/L |
| density | Density | g/cm3 |
| ph | pH value | - |
| sulphates | Potassium sulphate | g/L |
| alcohol | Alcohol by volume | % |

## Requirements

- Python 3.11
- Docker Desktop (for containerized deployment)

Python packages (see requirements.txt):

    scikit-learn==1.1.3
    numpy==1.23.5
    pandas==1.5.3
    scipy==1.9.3
    joblib==1.2.0
    fastapi==0.115.12
    uvicorn==0.34.2
    fastapi-offline==1.7.6

**Important:** scikit-learn must be pinned to 1.1.3 - the same version used to train best_model.pkl. Loading the pickle with a different version raises `ValueError: node array from the pickle has an incompatible dtype`.

## Installation

### Option A - Local (venv)

    python -m venv myenv
    source myenv/Scripts/activate      # Windows Git Bash
    # or: .\myenv\Scripts\Activate     # Windows PowerShell / Anaconda Prompt
    pip install -r requirements.txt

### Option B - Docker (recommended)

    docker build -t wine-api .
    docker run -d --name wine-api -p 9091:9091 wine-api

## Usage

### Run the server locally

    uvicorn main:app --reload --port 9091

### Run with Docker

    docker run -d --name wine-api -p 9091:9091 wine-api
    docker logs wine-api

Once running, the API is available at http://127.0.0.1:9091

**Why port 9091?** Windows reserves ports 7981-8080 for system services (Hyper-V/WSL2/Docker). Ports 8000 and 8001 fail with WinError 10013. Use 9091 or any port outside the excluded ranges.

## API Endpoints

### GET /

Health check / welcome message.

Response:

    {"message": "Welcome to wine quality FastAPI model."}

### POST /predict

Predict wine quality from physicochemical features.

Request body:

    {
      "fixed_acidity": 6.5,
      "volatile_acidity": 0.24,
      "citric_acid": 0.35,
      "residual_sugar": 6.0,
      "chlorides": 0.040,
      "free_sulfur_dioxide": 35.0,
      "total_sulfur_dioxide": 130.0,
      "density": 0.9930,
      "ph": 3.15,
      "sulphates": 0.55,
      "alcohol": 12.5
    }

Response:

    {"predicted quality": "good"}

### Interactive docs

FastAPI auto-generates Swagger UI at:

    http://127.0.0.1:9091/docs

Use POST /predict -> Try it out -> Execute to test without curl.

## Testing with curl

    curl -X POST http://127.0.0.1:9091/predict \
      -H "Content-Type: application/json" \
      -d '{
        "fixed_acidity": 6.5,
        "volatile_acidity": 0.24,
        "citric_acid": 0.35,
        "residual_sugar": 6.0,
        "chlorides": 0.040,
        "free_sulfur_dioxide": 35.0,
        "total_sulfur_dioxide": 130.0,
        "density": 0.9930,
        "ph": 3.15,
        "sulphates": 0.55,
        "alcohol": 12.5
      }'

## Model Training (summary)

The model was trained in a Jupyter notebook:

1. Data: loaded winequality-white.csv, mapped quality scores to 3 classes:

       quality_map = {3:'bad', 4:'bad', 5:'average', 6:'average', 7:'good', 8:'good', 9:'good'}

2. Split: 80/20 train/test, stratified by class.
3. Models compared: Logistic Regression, Random Forest, Decision Tree, Gaussian Naive Bayes, KNN, SVM.
4. Scaling: applied inside Pipeline(StandardScaler + estimator) for scale-sensitive models (LR, KNN, SVM). Tree models (RF, DT) need no scaling.
5. Tuning: GridSearchCV with 5-fold cross-validation on Random Forest (n_estimators, max_depth, min_samples_split).
6. Saved: best estimator dumped with `joblib.dump(grid_search.best_estimator_, "best_model.pkl")`.

## Docker Notes

- Base image: python:3.11-slim (must match the Python version that trained the model)
- Dockerfile is layer-cached: requirements.txt is copied and installed before main.py - so editing code doesn't trigger a pip reinstall.
- First build: ~5-10 minutes (downloads wheels)
- Rebuild after code change: seconds (pip layer cached)
- Rebuild after requirements.txt change: full pip reinstall

### Common Docker commands

    docker stop wine-api          # stop container
    docker start wine-api         # start again
    docker restart wine-api       # restart
    docker logs -f wine-api       # follow logs
    docker rm -f wine-api         # delete container
    docker rmi wine-api           # delete image

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| ValueError: node array from the pickle has an incompatible dtype | scikit-learn version mismatch | Pin scikit-learn==1.1.3 in requirements.txt |
| WinError 10013 on port 8000/8001 | Windows reserved range 7981-8080 | Use port 9091 |
| ModuleNotFoundError: No module named 'fastapi' | venv not activated | .\myenv\Scripts\Activate |
| docker: Error response from daemon: Conflict | Container name already in use | docker start wine-api instead of docker run |
| Docker build times out on pip | Slow network | Add --timeout 600 --retries 10 to pip install |

## License

This project uses the publicly available UCI Wine Quality dataset: https://archive.ics.uci.edu/dataset/186/wine+quality

## Author

**Ali Ahmadi** - https://github.com/aaliahmadi

## Automated Docker Builds (GitHub Actions + GHCR)

This repository uses GitHub Actions to automatically build the Docker image and publish it to the GitHub Container Registry (GHCR) on every push to `main`.

### What this means

- Source code + `Dockerfile` live in the repository (the "recipe")
- GitHub Actions builds the image on every push (the "baker")
- The finished image is stored in GHCR (the "warehouse")
- Anyone can `docker pull` the image without cloning the repo or building anything

### Workflow file

    .github/workflows/docker-publish.yml

Triggers on every push to `main`. Steps:

1. Checkout the repository
2. Log in to GHCR using the auto-provided `GITHUB_TOKEN`
3. Extract image tags and labels from Git metadata
4. Build the image and push it to GHCR

### Published image

    ghcr.io/aaliahmadi/wine-quality-api:latest

Browse it under the **Packages** tab on the GitHub profile, linked to this repository.

### Run the published image (no clone, no build)

    docker pull ghcr.io/aaliahmadi/wine-quality-api:latest
    docker run -d --name wine-api -p 9091:9091 ghcr.io/aaliahmadi/wine-quality-api:latest

Then open http://127.0.0.1:9091/docs

### Build locally vs pull from GHCR

| Approach | Command | When to use |
|---|---|---|
| Build locally | docker build -t wine-api . | You changed code or the Dockerfile |
| Pull from GHCR | docker pull ghcr.io/aaliahmadi/wine-quality-api:latest | You just want to run the API |

If the GHCR package is private, authenticate first:

    echo $GITHUB_TOKEN | docker login ghcr.io -u aaliahmadi --password-stdin

Once the workflow has run successfully at least once, the image is available under the Packages tab of the repository.
