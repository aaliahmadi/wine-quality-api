# Wine Quality Prediction API

A machine learning API that predicts the quality of white wine from its physicochemical properties. Built with scikit-learn and served with FastAPI, fully containerized with Docker.

## Overview

This project trains several classifiers on the [UCI White Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) and exposes the best-performing model as a REST API.

- **Dataset:** 4,898 samples, 11 physicochemical features
- **Task:** Multi-class classification (`bad` / `average` / `good`)
- **Best model:** Random Forest Classifier (saved as `best_model.pkl`)
- **API:** FastAPI + Uvicorn
- **Deployment:** Docker

## Project Structure
