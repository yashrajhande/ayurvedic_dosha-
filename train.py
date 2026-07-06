import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

def main():
    # 1. Load the dataset
    print("Step 1: Loading dataset 'mimic_ed_with_herb_recommendations.csv'...")
    try:
        df = pd.read_csv("mimic_ed_with_herb_recommendations.csv")
    except FileNotFoundError:
        print("Error: 'mimic_ed_with_herb_recommendations.csv' not found. Checking fallback...")
        df = pd.read_csv("dosha_recommendation_cards.csv")
        
    # 2. Define Features and Target
    features = ['heart_rate', 'spo2', 'temperature_c']
    # Use 'dosha_simple' or 'dosha_predicted' as target label
    target = 'dosha_simple' if 'dosha_simple' in df.columns else 'dosha_predicted'
    
    # 3. Clean Dataset
    initial_len = len(df)
    df = df.dropna(subset=features + [target])
    print(f"Step 2: Cleaned dataset. Dropped missing values. Kept {len(df)} of {initial_len} rows.")
    
    X = df[features]
    y = df[target]
    
    # 4. Train-Test Split (80% training, 20% testing)
    # Stratified split ensures equal distribution of Vata, Pitta, and Kapha across splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y
    )
    print(f"Step 3: Split data. Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
    
    # 5. Initialize & Train the Random Forest Classifier
    print("Step 4: Training the Random Forest Classifier model (100 Trees)...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced'
    )
    rf_model.fit(X_train, y_train)
    
    # 6. Evaluate Model on Test Data
    print("Step 5: Evaluating model on test dataset...")
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n=================== MODEL EVALUATION METRICS ===================")
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report (Precision, Recall, F1-Score):")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("================================================================")
    
    # 7. Save Model back to disk
    model_filename = "dosha_rf_model.pkl"
    joblib.dump(rf_model, model_filename)
    print(f"\nStep 6: Model successfully trained and saved as '{model_filename}'!")

if __name__ == "__main__":
    main()
