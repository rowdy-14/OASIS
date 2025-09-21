# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")

# Step 2: Load and explore the data
df = pd.read_csv('car data.csv')

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistical Summary:")
print(df.describe())

# Step 3: Data Preprocessing
# Create a copy of the original dataframe
car_data = df.copy()

# Calculate car age instead of using year
car_data['Car_Age'] = 2023 - car_data['Year']  # Assuming current year is 2023

# Drop the Year column as we have Car_Age
car_data.drop('Year', axis=1, inplace=True)

# Check for unique values in categorical columns
print("\nUnique values in categorical columns:")
print("Fuel_Type:", car_data['Fuel_Type'].unique())
print("Selling_type:", car_data['Selling_type'].unique())
print("Transmission:", car_data['Transmission'].unique())

# Encode categorical variables
label_encoders = {}
categorical_cols = ['Fuel_Type', 'Selling_type', 'Transmission']

for col in categorical_cols:
    le = LabelEncoder()
    car_data[col] = le.fit_transform(car_data[col])
    label_encoders[col] = le
    print(f"{col} encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Drop Car_Name as it has too many unique values for encoding
car_data.drop('Car_Name', axis=1, inplace=True)

print("\nData after preprocessing:")
print(car_data.head())

# Step 4: Exploratory Data Analysis (EDA)
# Set up the visualization framework
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Car Data Analysis', fontsize=16)

# 1. Selling Price Distribution
axes[0, 0].hist(car_data['Selling_Price'], bins=30, edgecolor='black')
axes[0, 0].set_title('Selling Price Distribution')
axes[0, 0].set_xlabel('Selling Price')
axes[0, 0].set_ylabel('Frequency')

# 2. Present Price Distribution
axes[0, 1].hist(car_data['Present_Price'], bins=30, edgecolor='black', color='orange')
axes[0, 1].set_title('Present Price Distribution')
axes[0, 1].set_xlabel('Present Price')
axes[0, 1].set_ylabel('Frequency')

# 3. Kilometers Driven Distribution
axes[0, 2].hist(car_data['Driven_kms'], bins=30, edgecolor='black', color='green')
axes[0, 2].set_title('Kilometers Driven Distribution')
axes[0, 2].set_xlabel('Kilometers Driven')
axes[0, 2].set_ylabel('Frequency')

# 4. Fuel Type vs Selling Price
sns.boxplot(x='Fuel_Type', y='Selling_Price', data=car_data, ax=axes[1, 0])
axes[1, 0].set_title('Selling Price by Fuel Type')
axes[1, 0].set_xlabel('Fuel Type (0:CNG, 1:Diesel, 2:Petrol)')
axes[1, 0].set_ylabel('Selling Price')

# 5. Transmission vs Selling Price
sns.boxplot(x='Transmission', y='Selling_Price', data=car_data, ax=axes[1, 1])
axes[1, 1].set_title('Selling Price by Transmission')
axes[1, 1].set_xlabel('Transmission (0:Automatic, 1:Manual)')
axes[1, 1].set_ylabel('Selling Price')

# 6. Car Age vs Selling Price
axes[1, 2].scatter(car_data['Car_Age'], car_data['Selling_Price'], alpha=0.6)
axes[1, 2].set_title('Car Age vs Selling Price')
axes[1, 2].set_xlabel('Car Age (years)')
axes[1, 2].set_ylabel('Selling Price')

plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
correlation_matrix = car_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# Step 5: Prepare data for modeling
# Separate features and target
X = car_data.drop('Selling_Price', axis=1)
y = car_data['Selling_Price']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Step 6: Model Training and Evaluation
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    # Train the model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
    cv_mean = cv_scores.mean()
    
    # Store results
    results[name] = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'CV Mean': cv_mean
    }
    
    print(f"\n{name} Performance:")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    print(f"Cross-Validation R2 Mean: {cv_mean:.4f}")

# Compare model performance
results_df = pd.DataFrame(results).T
print("\nModel Comparison:")
print(results_df)

# Step 7: Feature Importance Analysis (for tree-based models)
# Get feature importance from Random Forest
feature_importance = models['Random Forest'].feature_importances_
feature_names = X.columns

# Create a DataFrame for feature importance
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (Random Forest):")
print(importance_df)

# Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importance (Random Forest)')
plt.tight_layout()
plt.show()

# Step 8: Hyperparameter Tuning for the Best Model
from sklearn.model_selection import GridSearchCV

# Let's tune the Random Forest model as it's often good for tabular data
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

rf = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

print("\nBest parameters for Random Forest:")
print(grid_search.best_params_)
print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

# Train the tuned model
best_rf = grid_search.best_estimator_
best_rf.fit(X_train_scaled, y_train)

# Evaluate the tuned model
y_pred_tuned = best_rf.predict(X_test_scaled)
r2_tuned = r2_score(y_test, y_pred_tuned)
rmse_tuned = np.sqrt(mean_squared_error(y_test, y_pred_tuned))

print(f"\nTuned Random Forest Performance:")
print(f"R2 Score: {r2_tuned:.4f}")
print(f"RMSE: {rmse_tuned:.4f}")

# Step 9: Create a prediction function
def predict_car_price(present_price, driven_kms, fuel_type, selling_type, transmission, owner, car_age):
    """
    Predict car selling price based on input features
    
    Parameters:
    present_price: Current showroom price
    driven_kms: Kilometers driven
    fuel_type: 0 for CNG, 1 for Diesel, 2 for Petrol
    selling_type: 0 for Dealer, 1 for Individual
    transmission: 0 for Automatic, 1 for Manual
    owner: Number of previous owners
    car_age: Age of the car in years
    """
    # Create feature array
    features = np.array([[present_price, driven_kms, fuel_type, selling_type, transmission, owner, car_age]])
    
    # Scale the features
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = best_rf.predict(features_scaled)
    
    return prediction[0]

# Test the prediction function with an example
example_prediction = predict_car_price(
    present_price=8.5,
    driven_kms=35000,
    fuel_type=2,  # Petrol
    selling_type=0,  # Dealer
    transmission=1,  # Manual
    owner=0,
    car_age=5
)

print(f"\nExample Prediction: A 5-year old petrol car with 35,000 km driven")
print(f"Present price: 8.5 lakhs, Predicted selling price: {example_prediction:.2f} lakhs")

# Step 10: Save the model for future use
import joblib

# Save the model and preprocessing objects
joblib.dump(best_rf, 'car_price_predictor.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')

print("\nModel and preprocessing objects saved successfully!")