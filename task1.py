import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# Sample housing dataset
data = pd.DataFrame({
    'square_footage': [1500, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3500,
                      1600, 1900, 2100, 2300, 2500, 2700, 2900, 3100, 3300, 3600,
                      1400, 1700, 1950, 2150, 2350, 2550, 2750, 2950, 3150, 3400,
                      1450, 1750, 1850, 2050, 2250, 2450, 2650, 2850, 3050, 3250],
    
    'bedrooms': [2, 3, 3, 3, 4, 4, 4, 4, 5, 5,
                2, 3, 3, 3, 4, 4, 4, 4, 5, 5,
                2, 3, 3, 3, 4, 4, 4, 4, 5, 5,
                2, 3, 3, 3, 4, 4, 4, 4, 5, 5],
    
    'bathrooms': [1, 2, 2, 2, 2, 3, 3, 3, 3, 4,
                 1, 2, 2, 2, 2, 3, 3, 3, 3, 4,
                 1, 2, 2, 2, 2, 3, 3, 3, 3, 4,
                 1, 2, 2, 2, 2, 3, 3, 3, 3, 4],
    
    'price': [250000, 320000, 350000, 380000, 420000, 460000, 490000, 520000, 560000, 610000,
             260000, 330000, 360000, 390000, 430000, 470000, 500000, 530000, 570000, 620000,
             240000, 310000, 340000, 370000, 410000, 450000, 480000, 510000, 550000, 600000,
             245000, 315000, 345000, 375000, 415000, 455000, 485000, 515000, 555000, 605000]
})

print("Housing Dataset Overview:")
print("=" * 50)
print(f"Dataset shape: {data.shape}")
print("\nFirst 10 rows:")
print(data.head(10))
print("\nDataset statistics:")
print(data.describe())
print("\n" + "=" * 50 + "\n")

# Check for missing values
print("Missing values check:")
print(data.isnull().sum())
print("\n" + "=" * 50 + "\n")

# Explore correlations
print("Correlation Matrix:")
correlation_matrix = data.corr()
print(correlation_matrix)

# Visualize correlations
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.show()

# Prepare features and target
X = data[['square_footage', 'bedrooms', 'bathrooms']]
y = data['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")
print("\n" + "=" * 50 + "\n")

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Model evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Coefficients:")
print(f"Intercept: ${model.intercept_:,.2f}")
print(f"Square Footage Coefficient: ${model.coef_[0]:.2f} (per sqft)")
print(f"Bedrooms Coefficient: ${model.coef_[1]:,.2f} (per bedroom)")
print(f"Bathrooms Coefficient: ${model.coef_[2]:,.2f} (per bathroom)")

print("\nModel Performance Metrics:")
print(f"Mean Squared Error (MSE): ${mse:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R-squared (R²): {r2:.4f}")
print(f"Adjusted R-squared: {1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1):.4f}")

print("\n" + "=" * 50 + "\n")

# Example predictions
examples = pd.DataFrame({
    'square_footage': [2000, 3000, 2500],
    'bedrooms': [3, 4, 3],
    'bathrooms': [2, 3, 2]
})

predicted_prices = model.predict(examples)

print("Example Predictions:")
for i, (sqft, bed, bath) in enumerate(zip(examples['square_footage'], examples['bedrooms'], examples['bathrooms'])):
    print(f"House {i+1}: {sqft} sqft, {bed} bed, {bath} bath → Predicted Price: ${predicted_prices[i]:,.2f}")

# Visualization
plt.figure(figsize=(15, 10))

# Plot 1: Actual vs Predicted prices
plt.subplot(2, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Prices ($)')
plt.ylabel('Predicted Prices ($)')
plt.title('Actual vs Predicted Prices')
plt.grid(True, alpha=0.3)

# Plot 2: Residuals
plt.subplot(2, 2, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.7, color='green')
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Prices ($)')
plt.ylabel('Residuals ($)')
plt.title('Residual Plot')
plt.grid(True, alpha=0.3)

# Plot 3: Feature importance
plt.subplot(2, 2, 3)
feature_names = ['Square Footage', 'Bedrooms', 'Bathrooms']
feature_importance = np.abs(model.coef_)
colors = ['skyblue', 'lightgreen', 'lightcoral']
plt.bar(feature_names, feature_importance, color=colors)
plt.xlabel('Features')
plt.ylabel('Coefficient Magnitude')
plt.title('Feature Importance (Coefficient Magnitude)')
plt.xticks(rotation=45)

# Plot 4: Distribution of residuals
plt.subplot(2, 2, 4)
plt.hist(residuals, bins=15, alpha=0.7, color='orange', edgecolor='black')
plt.axvline(x=0, color='r', linestyle='--', lw=2)
plt.xlabel('Residuals ($)')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional analysis
print("\nAdditional Analysis:")
print("=" * 30)

# Check model assumptions
print(f"\nResidual Analysis:")
print(f"Mean of residuals: ${residuals.mean():.2f}")
print(f"Standard deviation of residuals: ${residuals.std():.2f}")
print(f"Residuals range: ${residuals.min():.2f} to ${residuals.max():.2f}")

# Check if residuals are normally distributed
from scipy import stats
stat, p_value = stats.shapiro(residuals)
print(f"\nNormality test (Shapiro-Wilk): p-value = {p_value:.4f}")
if p_value > 0.05:
    print("Residuals appear to be normally distributed (good)")
else:
    print("Residuals may not be normally distributed")

# Feature relationships visualization
plt.figure(figsize=(15, 5))

# Square footage vs Price
plt.subplot(1, 3, 1)
plt.scatter(data['square_footage'], data['price'], alpha=0.7)
plt.xlabel('Square Footage')
plt.ylabel('Price ($)')
plt.title('Square Footage vs Price')

# Bedrooms vs Price
plt.subplot(1, 3, 2)
plt.scatter(data['bedrooms'], data['price'], alpha=0.7)
plt.xlabel('Number of Bedrooms')
plt.ylabel('Price ($)')
plt.title('Bedrooms vs Price')

# Bathrooms vs Price
plt.subplot(1, 3, 3)
plt.scatter(data['bathrooms'], data['price'], alpha=0.7)
plt.xlabel('Number of Bathrooms')
plt.ylabel('Price ($)')
plt.title('Bathrooms vs Price')

plt.tight_layout()
plt.show()

# Save the model (optional)
import joblib
joblib.dump(model, 'house_price_predictor.pkl')
print("\nModel saved as 'house_price_predictor.pkl'")