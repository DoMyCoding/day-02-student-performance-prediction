"""
Student Performance Prediction Model
=====================================
This script predicts student performance based on various factors like study hours,
attendance, previous scores, and other academic indicators.

Author: Emily Carter
Date: 2026-05-06
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# 1. GENERATE SYNTHETIC STUDENT PERFORMANCE DATASET
# ============================================================================

def generate_student_data(n_students=500, random_state=42):
    """
    Generate synthetic student performance data.
    
    Features:
    - study_hours: Average hours studied per week
    - attendance: Attendance percentage
    - previous_score: Score from previous semester
    - sleep_hours: Average sleep hours per night
    - extracurricular: Hours spent in extracurricular activities
    - family_income: Family income level (1-5 scale)
    - parent_education: Parent's education level (1-5 scale)
    - target: Final exam score (0-100)
    """
    np.random.seed(random_state)
    
    data = {
        'study_hours': np.random.uniform(2, 10, n_students),
        'attendance': np.random.uniform(60, 100, n_students),
        'previous_score': np.random.uniform(40, 95, n_students),
        'sleep_hours': np.random.uniform(4, 10, n_students),
        'extracurricular': np.random.uniform(0, 8, n_students),
        'family_income': np.random.randint(1, 6, n_students),
        'parent_education': np.random.randint(1, 6, n_students),
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variable with realistic relationships
    df['final_score'] = (
        df['study_hours'] * 4 +
        df['attendance'] * 0.3 +
        df['previous_score'] * 0.5 +
        df['sleep_hours'] * 1.5 +
        df['extracurricular'] * 0.5 +
        df['family_income'] * 1 +
        df['parent_education'] * 1.5 +
        np.random.normal(0, 5, n_students)
    )
    
    # Clip scores to 0-100 range
    df['final_score'] = df['final_score'].clip(0, 100)
    
    return df

# ============================================================================
# 2. DATA EXPLORATION AND VISUALIZATION
# ============================================================================

def explore_data(df):
    """Perform exploratory data analysis."""
    print("\n" + "="*70)
    print("DATASET OVERVIEW")
    print("="*70)
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nCorrelation with Final Score:\n{df.corr()['final_score'].sort_values(ascending=False)}")

def visualize_data(df):
    """Create visualizations for the dataset."""
    # 1. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=1)
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: correlation_heatmap.png")
    plt.close()
    
    # 2. Distribution of Final Scores
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(df['final_score'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Final Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Final Scores', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(df['final_score'], vert=True)
    plt.ylabel('Final Score', fontsize=12)
    plt.title('Box Plot of Final Scores', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('score_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: score_distribution.png")
    plt.close()
    
    # 3. Feature vs Final Score Scatter Plots
    features = ['study_hours', 'attendance', 'previous_score', 'sleep_hours']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    
    for idx, feature in enumerate(features):
        axes[idx].scatter(df[feature], df['final_score'], alpha=0.6, s=50, color='steelblue')
        axes[idx].set_xlabel(feature.replace('_', ' ').title(), fontsize=11)
        axes[idx].set_ylabel('Final Score', fontsize=11)
        axes[idx].set_title(f'{feature.replace("_", " ").title()} vs Final Score', 
                           fontsize=12, fontweight='bold')
        axes[idx].grid(alpha=0.3)
        
        # Add trend line
        z = np.polyfit(df[feature], df['final_score'], 1)
        p = np.poly1d(z)
        axes[idx].plot(df[feature].sort_values(), p(df[feature].sort_values()), 
                      "r--", alpha=0.8, linewidth=2)
    
    plt.tight_layout()
    plt.savefig('features_vs_score.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: features_vs_score.png")
    plt.close()

# ============================================================================
# 3. MODEL TRAINING AND EVALUATION
# ============================================================================

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance."""
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    print("\n" + "="*70)
    print("MODEL TRAINING AND EVALUATION")
    print("="*70)
    
    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'predictions': y_pred,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        print(f"\n{name}:")
        print(f"  R² Score: {r2:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
    
    return results

def visualize_predictions(results, y_test):
    """Visualize model predictions vs actual values."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    for idx, (name, data) in enumerate(results.items()):
        axes[idx].scatter(y_test, data['predictions'], alpha=0.6, s=50, color='steelblue')
        axes[idx].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                      'r--', lw=2, label='Perfect Prediction')
        axes[idx].set_xlabel('Actual Score', fontsize=11)
        axes[idx].set_ylabel('Predicted Score', fontsize=11)
        axes[idx].set_title(f'{name}\n(R² = {data["r2"]:.4f})', fontsize=12, fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_predictions.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: model_predictions.png")
    plt.close()

def feature_importance(results, feature_names):
    """Visualize feature importance for tree-based models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Random Forest
    rf_model = results['Random Forest']['model']
    rf_importance = rf_model.feature_importances_
    
    axes[0].barh(feature_names, rf_importance, color='steelblue')
    axes[0].set_xlabel('Importance', fontsize=11)
    axes[0].set_title('Random Forest - Feature Importance', fontsize=12, fontweight='bold')
    axes[0].grid(axis='x', alpha=0.3)
    
    # Gradient Boosting
    gb_model = results['Gradient Boosting']['model']
    gb_importance = gb_model.feature_importances_
    
    axes[1].barh(feature_names, gb_importance, color='coral')
    axes[1].set_xlabel('Importance', fontsize=11)
    axes[1].set_title('Gradient Boosting - Feature Importance', fontsize=12, fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: feature_importance.png")
    plt.close()

# ============================================================================
# 4. PREDICTION FUNCTION
# ============================================================================

def predict_student_performance(model, scaler, study_hours, attendance, previous_score, 
                               sleep_hours, extracurricular, family_income, parent_education):
    """
    Predict student performance for a single student.
    
    Parameters:
    - study_hours: Average hours studied per week (2-10)
    - attendance: Attendance percentage (60-100)
    - previous_score: Score from previous semester (40-95)
    - sleep_hours: Average sleep hours per night (4-10)
    - extracurricular: Hours in extracurricular activities (0-8)
    - family_income: Family income level (1-5)
    - parent_education: Parent's education level (1-5)
    """
    
    input_data = np.array([[study_hours, attendance, previous_score, sleep_hours, 
                           extracurricular, family_income, parent_education]])
    
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    
    return max(0, min(100, prediction))  # Clip to 0-100

# ============================================================================
# 5. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("STUDENT PERFORMANCE PREDICTION MODEL")
    print("="*70)
    
    # Generate dataset
    print("\n[1/5] Generating synthetic student dataset...")
    df = generate_student_data(n_students=500)
    
    # Explore data
    print("\n[2/5] Exploring dataset...")
    explore_data(df)
    
    # Visualize data
    print("\n[3/5] Creating visualizations...")
    visualize_data(df)
    
    # Prepare data for modeling
    print("\n[4/5] Training models...")
    X = df.drop('final_score', axis=1)
    y = df['final_score']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Visualize results
    print("\n[5/5] Visualizing results...")
    visualize_predictions(results, y_test)
    feature_importance(results, X.columns)
    
    # Example prediction
    print("\n" + "="*70)
    print("EXAMPLE PREDICTION")
    print("="*70)
    best_model = results['Gradient Boosting']['model']
    
    predicted_score = predict_student_performance(
        best_model, scaler,
        study_hours=7,
        attendance=85,
        previous_score=78,
        sleep_hours=7,
        extracurricular=3,
        family_income=3,
        parent_education=4
    )
    
    print(f"\nStudent Profile:")
    print(f"  Study Hours: 7 hrs/week")
    print(f"  Attendance: 85%")
    print(f"  Previous Score: 78")
    print(f"  Sleep Hours: 7 hrs/night")
    print(f"  Extracurricular: 3 hrs/week")
    print(f"  Family Income Level: 3/5")
    print(f"  Parent Education Level: 4/5")
    print(f"\n✓ Predicted Final Score: {predicted_score:.2f}/100")
    
    print("\n" + "="*70)
    print("✓ All visualizations saved successfully!")
    print("="*70 + "\n")
