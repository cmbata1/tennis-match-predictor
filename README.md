# 🎾 Tennis Match Predictor

Predict tennis match outcomes with classical ML models and a Streamlit demo.

![App Demo](screenshots/demo.gif)


---

## ✨ Features
- Preprocess historical ATP/WTA match data from [tennis-data.co.uk](http://www.tennis-data.co.uk/alldata.php).  
- Train classical ML models (Logistic Regression, Random Forest, Gradient Boosting).  
- Save models locally with `joblib` for predictions.  
- Interactive Streamlit app (`app/app.py`) to input matchups and view predictions.  
- Unit tests for feature extraction and preprocessing.

⚠️ Note: The trained model (`rf_baseline.joblib`) is not included in this repo because it exceeds GitHub’s 100 MB file limit.  
You can train your own model locally by following the steps below.

---

## 📊 Dataset
- Historical tennis results from [tennis-data.co.uk](http://www.tennis-data.co.uk/alldata.php).  
- A small sample dataset is included in `data/` for quick testing.  
- To train on the full dataset, download additional seasons from tennis-data.co.uk and place them in the `data/` directory.

---

## ⚙️ Quickstart

```bash
# create virtual environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# build dataset
python src/build_dataset.py

# train model (saved to models/rf_baseline.joblib)
python src/train.py

# launch the Streamlit app
streamlit run app/app.py
