import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# --- STREAMLIT APP CONFIGURATION ---
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DATA LOADING AND PREPROCESSING (Done in-app) ---
# Using st.cache_resource to cache the expensive data loading and model training
@st.cache_resource
def load_data_and_train_model():
    """
    Loads the diabetes dataset, handles missing values, splits the data, and trains models.
    """
    try:
        # Load the dataset from a public URL
        df = pd.read_csv("https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv")
    except Exception as e:
        st.error(f"Error loading dataset: {e}. Please ensure you have an internet connection.")
        return None, None, None, None, None, None

    # Replace '0' values for certain features with the mean of the column
    cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_to_impute:
        df[col] = df[col].replace(0, np.nan)
        df[col].fillna(df[col].mean(), inplace=True)
    
    # Define features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # --- MODEL TRAINING ---
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    performance_metrics = {}
    best_model = None
    best_score = 0
    
    for name, model in models.items():
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        
        # Train on the full training set
        model.fit(X_train_scaled, y_train)
        
        performance_metrics[name] = {
            'CV Accuracy': np.mean(cv_scores),
            'Trained Model': model
        }
        
        if np.mean(cv_scores) > best_score:
            best_score = np.mean(cv_scores)
            best_model = model

    return df, scaler, best_model, X_test_scaled, y_test, performance_metrics

# Load data and train models
with st.spinner("Preparing data and training models... This may take a moment."):
    df, scaler, best_model, X_test_scaled, y_test, performance_metrics = load_data_and_train_model()

# --- STREAMLIT SIDEBAR ---
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Select a section", 
                            ["Data Exploration", "Visualisation", "Model Performance", "Prediction"])
st.sidebar.info("This application uses machine learning to predict the likelihood of diabetes based on several health metrics.")


# --- MAIN PAGE CONTENT ---
st.title("🧬 Diabetes Prediction Application")
st.write("This app is a solution for the Datasets Selection and Model Training assignment. It provides a comprehensive analysis of the diabetes dataset and allows for real-time predictions using a trained machine learning model.")

if df is None:
    st.stop()


# --- SECTION 1: DATA EXPLORATION ---
if page == "Data Exploration":
    st.header("1. Data Exploration")
    
    st.subheader("Dataset Overview")
    st.write(f"The dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")
    st.write("Here are the column names and their data types:")
    st.dataframe(pd.DataFrame(df.info()))
    
    st.subheader("Sample Data")
    st.dataframe(df.head())
    
    st.subheader("Interactive Data Filtering")
    age_min, age_max = int(df['Age'].min()), int(df['Age'].max())
    age_filter = st.slider("Filter by Age", age_min, age_max, (age_min, age_max))
    
    filtered_df = df[(df['Age'] >= age_filter[0]) & (df['Age'] <= age_filter[1])]
    st.write(f"Displaying **{len(filtered_df)}** rows after filtering:")
    st.dataframe(filtered_df)

# --- SECTION 2: VISUALISATION ---
elif page == "Visualisation":
    st.header("2. Visualisation")
    
    st.subheader("Correlation Heatmap")
    fig1, ax1 = plt.subplots()
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='viridis', ax=ax1)
    st.pyplot(fig1)
    
    st.subheader("Outcome Distribution")
    fig2, ax2 = plt.subplots()
    sns.countplot(x='Outcome', data=df, ax=ax2)
    ax2.set_xticklabels(['No Diabetes', 'Diabetes'])
    st.pyplot(fig2)
    
    st.subheader("Interactive Histogram")
    feature = st.selectbox(
        "Select a feature to visualise",
        df.drop('Outcome', axis=1).columns
    )
    
    fig3, ax3 = plt.subplots()
    sns.histplot(data=df, x=feature, hue='Outcome', kde=True, ax=ax3, palette='dark')
    st.pyplot(fig3)

# --- SECTION 3: MODEL PERFORMANCE ---
elif page == "Model Performance":
    st.header("3. Model Performance")
    
    st.subheader("Model Comparison")
    
    y_pred_lr = performance_metrics['Logistic Regression']['Trained Model'].predict(X_test_scaled)
    y_pred_rf = performance_metrics['Random Forest']['Trained Model'].predict(X_test_scaled)
    
    metrics_df = pd.DataFrame({
        'Model': ['Logistic Regression', 'Random Forest'],
        'Accuracy': [accuracy_score(y_test, y_pred_lr), accuracy_score(y_test, y_pred_rf)],
        'Precision': [precision_score(y_test, y_pred_lr), precision_score(y_test, y_pred_rf)],
        'Recall': [recall_score(y_test, y_pred_lr), recall_score(y_test, y_pred_rf)],
        'F1-Score': [f1_score(y_test, y_pred_lr), f1_score(y_test, y_pred_rf)],
    }).set_index('Model')
    
    st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'))
    
    st.write(f"The **Random Forest** model had a higher cross-validation accuracy of **{performance_metrics['Random Forest']['CV Accuracy']:.2f}** and was selected as the best model.")
    
    st.subheader("Confusion Matrix for the Best Model")
    y_pred_best = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_best)
    
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Diabetes', 'Diabetes'])
    disp.plot(cmap=plt.cm.Blues, ax=ax4)
    st.pyplot(fig4)
    st.write("The confusion matrix visualises the performance of the model on the test data.")
    st.markdown("""
        - **True Positive (TP):** Correctly predicted as having diabetes.
        - **True Negative (TN):** Correctly predicted as not having diabetes.
        - **False Positive (FP):** Incorrectly predicted as having diabetes. (Type I Error)
        - **False Negative (FN):** Incorrectly predicted as not having diabetes. (Type II Error)
    """)

# --- SECTION 4: PREDICTION ---
elif page == "Prediction":
    st.header("4. Model Prediction")
    st.write("Enter the values for the health metrics below to get a real-time prediction.")
    
    user_inputs = {}
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        user_inputs['Pregnancies'] = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, help="Number of times pregnant.")
        user_inputs['Glucose'] = st.number_input("Glucose", min_value=0, max_value=200, value=120, help="Plasma glucose concentration a 2 hours in an oral glucose tolerance test.")
        user_inputs['BloodPressure'] = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70, help="Diastolic blood pressure (mm Hg).")
    
    with col2:
        user_inputs['SkinThickness'] = st.number_input("Skin Thickness", min_value=0, max_value=100, value=30, help="Triceps skin fold thickness (mm).")
        user_inputs['Insulin'] = st.number_input("Insulin", min_value=0, max_value=850, value=80, help="2-Hour serum insulin (mu U/ml).")
        user_inputs['BMI'] = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0, step=0.1, help="Body mass index (weight in kg/(height in m)^2).")
    
    with col3:
        user_inputs['DiabetesPedigreeFunction'] = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5, step=0.01, help="A function that scores likelihood of diabetes based on family history.")
        user_inputs['Age'] = st.number_input("Age", min_value=1, max_value=120, value=35, help="Age in years.")
        
    if st.button("Predict"):
        with st.spinner("Making prediction..."):
            try:
                input_df = pd.DataFrame([user_inputs])
                input_scaled = scaler.transform(input_df)
                
                prediction = best_model.predict(input_scaled)
                prediction_proba = best_model.predict_proba(input_scaled)
                
                st.subheader("Prediction Result")
                if prediction[0] == 1:
                    st.error("Based on the input values, the model predicts that the person **is likely to have diabetes**.")
                else:
                    st.success("Based on the input values, the model predicts that the person **is not likely to have diabetes**.")
                
                st.subheader("Prediction Confidence")
                st.write(f"The model's confidence for the prediction is:")
                proba_df = pd.DataFrame({
                    'Outcome': ['No Diabetes', 'Diabetes'],
                    'Probability': prediction_proba[0]
                })
                st.dataframe(proba_df.set_index('Outcome'))
                
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}. Please check your inputs.")