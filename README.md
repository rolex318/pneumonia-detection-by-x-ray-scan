# Dataset
url:-https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia


# Chest X-Ray AI


A Streamlit web app for detecting pneumonia from chest X-ray images using a pre-trained TensorFlow model.

## Project Structure

- `app.py` - Main Streamlit application.
- `requirements.txt` - Python dependencies required to run the app.
- `Model/pneumonia_model.h5` - Pre-trained TensorFlow pneumonia detection model.
- `NOTEBOOKS/Pneumonia.ipynb` - Jupyter notebook related to pneumonia model exploration or training.

## Features

- Upload chest X-ray images (`.jpg`, `.jpeg`, `.png`).
- Perform pneumonia detection with a deep learning model.
- Display prediction confidence and diagnosis.
- Generate a simple Grad-CAM style heatmap overlay for explainability.

## Requirements

- Python 3.10+ (or compatible)
- Streamlit
- TensorFlow
- NumPy
- Pillow
- OpenCV

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Running the App

From the project root, run:

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (typically `http://localhost:8501`).

## Usage

1. Open the Streamlit app in your browser.
2. Upload a chest X-ray image.
3. Click `Predict + Explain`.
4. View the diagnosis and confidence score.

## Notes

- The app expects the model file at `Model/pneumonia_model.h5`.
- The uploaded image is resized to `224x224` pixels for preprocessing.
- The app is designed for demonstration purposes and should not be used as a medical diagnosis tool.

## License

This repository does not include an explicit license. Add one if you plan to share or publish the project.
