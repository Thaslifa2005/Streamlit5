# Diabetes Prediction App

This project provides a machine learning model and a Streamlit web application to predict the likelihood of diabetes based on several health metrics.

## Project Structure

* `app.py`: The main Streamlit application script.
* `requirements.txt`: A list of all required Python libraries.
* `model.pkl`: A serialized file containing the best-performing machine learning model.
* `data/`: Directory to store the raw and preprocessed data.
* `notebooks/`: Directory for Jupyter notebooks used for data exploration and model training.

---

## Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <your-project>
    ```

2.  **Create and activate a virtual environment** (recommended):

    A virtual environment creates an isolated space for this project's dependencies, ensuring it doesn't interfere with other Python projects on your system.
    ```bash
    python -m venv venv
    ```

    To activate the environment:
    * **On macOS and Linux:**
        ```bash
        source venv/bin/activate
        ```
    * **On Windows:**
        ```bash
        venv\Scripts\activate
        ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Prepare the data and model:**

    * Run the `notebooks/model_training.ipynb` notebook to download the dataset, preprocess it, train the models, and save the best model to `model.pkl` and the preprocessed data to `data/diabetes.csv`.

5.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

---

## Usage

Once the app is running, navigate through the sidebar to explore the dataset, view data visualizations, and make real-time predictions using the trained model.# Streamlit5
# Streamlit5
