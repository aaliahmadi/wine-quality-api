\# Wine Quality Prediction API



A machine learning API that predicts the quality of white wine from its physicochemical properties. Built with scikit-learn and served with FastAPI, fully containerized with Docker.



\## Overview



This project trains several classifiers on the \[UCI White Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) and exposes the best-performing model as a REST API.



\- \*\*Dataset:\*\* 4,898 samples, 11 physicochemical features

\- \*\*Task:\*\* Multi-class classification (`bad` / `average` / `good`)

\- \*\*Best model:\*\* Random Forest Classifier (saved as `best\_model.pkl`)

\- \*\*API:\*\* FastAPI + Uvicorn

\- \*\*Deployment:\*\* Docker



\## Project Structure



```

wine\_ml\_project/

├── main.py                  # FastAPI application

├── best\_model.pkl           # Trained model (scikit-learn 1.1.3)

├── requirements.txt         # Python dependencies

├── Dockerfile               # Container definition

├── .dockerignore

├── .gitignore

└── README.md

```



\## Features



The model uses 11 input features:



| Feature | Description | Unit |

|---|---|---|

| `fixed\_acidity` | Titratable acidity | g/L |

| `volatile\_acidity` | Acetic acid content | g/L |

| `citric\_acid` | Citric acid | g/L |

| `residual\_sugar` | Residual sugar | g/L |

| `chlorides` | Sodium chloride | g/L |

| `free\_sulfur\_dioxide` | Free SO₂ | mg/L |

| `total\_sulfur\_dioxide` | Total SO₂ | mg/L |

| `density` | Density | g/cm³ |

| `ph` | pH value | — |

| `sulphates` | Potassium sulphate | g/L |

| `alcohol` | Alcohol by volume | % |



\## Requirements



\- Python 3.11

\- Docker Desktop (for containerized deployment)



Python packages (see `requirements.txt`):



```

scikit-learn==1.1.3

numpy==1.23.5

pandas==1.5.3

scipy==1.9.3

joblib==1.2.0

fastapi==0.115.12

uvicorn==0.34.2

fastapi-offline==1.7.6

```



> \*\*Important:\*\* `scikit-learn` must be pinned to \*\*1.1.3\*\* — the same version used to train `best\_model.pkl`. Loading the pickle with a different version raises `ValueError: node array from the pickle has an incompatible dtype`.



\## Installation



\### Option A — Local (venv)



```bash

python -m venv myenv

source myenv/Scripts/activate      # Windows Git Bash

\# or: .\\myenv\\Scripts\\Activate     # Windows PowerShell / Anaconda Prompt

pip install -r requirements.txt

```



\### Option B — Docker (recommended)



```bash

docker build -t wine-api .

docker run -d --name wine-api -p 9091:9091 wine-api

```



\## Usage



\### Run the server locally



```bash

uvicorn main:app --reload --port 9091

```



\### Run with Docker



```bash

docker run -d --name wine-api -p 9091:9091 wine-api

docker logs wine-api

```



Once running, the API is available at \*\*http://127.0.0.1:9091\*\*.



> \*\*Why port 9091?\*\* Windows reserves ports `7981–8080` for system services (Hyper-V/WSL2/Docker). Ports `8000` and `8001` fail with `WinError 10013`. Use `9091` or any port outside the excluded ranges.



\## API Endpoints



\### `GET /`



Health check / welcome message.



\*\*Response:\*\*

```json

{"message": "Welcome to wine quality FastAPI model."}

```



\### `POST /predict`



Predict wine quality from physicochemical features.



\*\*Request body:\*\*

```json

{

&nbsp; "fixed\_acidity": 6.5,

&nbsp; "volatile\_acidity": 0.24,

&nbsp; "citric\_acid": 0.35,

&nbsp; "residual\_sugar": 6.0,

&nbsp; "chlorides": 0.040,

&nbsp; "free\_sulfur\_dioxide": 35.0,

&nbsp; "total\_sulfur\_dioxide": 130.0,

&nbsp; "density": 0.9930,

&nbsp; "ph": 3.15,

&nbsp; "sulphates": 0.55,

&nbsp; "alcohol": 12.5

}

```



\*\*Response:\*\*

```json

{"predicted quality": "good"}

```



\### Interactive docs



FastAPI auto-generates Swagger UI at:



```

http://127.0.0.1:9091/docs

```



Use \*\*POST /predict → Try it out → Execute\*\* to test without `curl`.



\## Testing with curl



```bash

curl -X POST http://127.0.0.1:9091/predict \\

&nbsp; -H "Content-Type: application/json" \\

&nbsp; -d '{

&nbsp;   "fixed\_acidity": 6.5,

&nbsp;   "volatile\_acidity": 0.24,

&nbsp;   "citric\_acid": 0.35,

&nbsp;   "residual\_sugar": 6.0,

&nbsp;   "chlorides": 0.040,

&nbsp;   "free\_sulfur\_dioxide": 35.0,

&nbsp;   "total\_sulfur\_dioxide": 130.0,

&nbsp;   "density": 0.9930,

&nbsp;   "ph": 3.15,

&nbsp;   "sulphates": 0.55,

&nbsp;   "alcohol": 12.5

&nbsp; }'

```



\## Model Training (summary)



The model was trained in a Jupyter notebook:



1\. \*\*Data:\*\* loaded `winequality-white.csv`, mapped `quality` scores to 3 classes:

&nbsp;  ```python

&nbsp;  quality\_map = {3:'bad', 4:'bad', 5:'average', 6:'average', 7:'good', 8:'good', 9:'good'}

&nbsp;  ```

2\. \*\*Split:\*\* 80/20 train/test, stratified by class.

3\. \*\*Models compared:\*\* Logistic Regression, Random Forest, Decision Tree, Gaussian Naive Bayes, KNN, SVM.

4\. \*\*Scaling:\*\* applied inside `Pipeline(StandardScaler + estimator)` for scale-sensitive models (LR, KNN, SVM). Tree models (RF, DT) need no scaling.

5\. \*\*Tuning:\*\* `GridSearchCV` with 5-fold cross-validation on Random Forest (`n\_estimators`, `max\_depth`, `min\_samples\_split`).

6\. \*\*Saved:\*\* best estimator dumped with `joblib.dump(grid\_search.best\_estimator\_, "best\_model.pkl")`.



\## Docker Notes



\- \*\*Base image:\*\* `python:3.11-slim` (must match the Python version that trained the model)

\- \*\*Dockerfile is layer-cached:\*\* `requirements.txt` is copied and installed \*before\* `main.py` — so editing code doesn't trigger a pip reinstall.

\- \*\*First build:\*\* ~5–10 minutes (downloads wheels)

\- \*\*Rebuild after code change:\*\* seconds (pip layer cached)

\- \*\*Rebuild after `requirements.txt` change:\*\* full pip reinstall



\### Common Docker commands



```bash

docker stop wine-api          # stop container

docker start wine-api         # start again

docker restart wine-api       # restart

docker logs -f wine-api       # follow logs

docker rm -f wine-api         # delete container

docker rmi wine-api           # delete image

```



\## Troubleshooting



| Problem | Cause | Fix |

|---|---|---|

| `ValueError: node array from the pickle has an incompatible dtype` | scikit-learn version mismatch | Pin `scikit-learn==1.1.3` in `requirements.txt` |

| `WinError 10013` on port 8000/8001 | Windows reserved range 7981–8080 | Use port `9091` |

| `ModuleNotFoundError: No module named 'fastapi'` | venv not activated | `.\\myenv\\Scripts\\Activate` |

| `docker: Error response from daemon: Conflict` | Container name already in use | `docker start wine-api` instead of `docker run` |

| Docker build times out on pip | Slow network | Add `--timeout 600 --retries 10` to `pip install` |



\## License



This project uses the publicly available \[UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality).



\## Author



\*\*Ali Ahmadi\*\* — \[github.com/aaliahmadi](https://github.com/aaliahmadi)

