import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")

# Load the data with proper encoding
try:
    df = pd.read_csv('Unemployment in India.csv', encoding='utf-8')
except:
    try:
        df = pd.read_csv('Unemployment in India.csv', encoding='latin-1')
    except:
        df = pd.read_csv('Unemployment in India.csv', encoding='ISO-8859-1')

# Check the column names first
print("Column names in the dataset:")
print(df.columns.tolist())
print("\nFirst few rows of the dataset:")
print(df.head())

# Check if there's a BOM (Byte Order Mark) issue
df.columns = df.columns.str.replace('\ufeff', '')  # Remove BOM if present

# Rename columns if they have different names
column_mapping = {}
for col in df.columns:
    if 'date' in col.lower():
        column_mapping[col] = 'Date'
    elif 'unemployment' in col.lower():
        column_mapping[col] = 'Estimated Unemployment Rate (%)'
    elif 'employed' in col.lower():
        column_mapping[col] = 'Estimated Employed'
    elif 'labour' in col.lower() or 'participation' in col.lower():
        column_mapping[col] = 'Estimated Labour Participation Rate (%)'
    elif 'region' in col.lower():
        column_mapping[col] = 'Region'
    elif 'area' in col.lower():
        column_mapping[col] = 'Area'

if column_mapping:
    df = df.rename(columns=column_mapping)
    print("\nColumns after renaming:")
    print(df.columns.tolist())

# Data cleaning
# Remove empty rows
df = df.dropna(how='all')

# Check if Date column exists before trying to convert it
if 'Date' in df.columns:
    try:
        df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
    except:
        try:
            df['Date'] = pd.to_datetime(df['Date'], format='%m-%d-%Y')
        except:
            print("Could not parse date column. Using as is.")
else:
    print("Warning: 'Date' column not found in the dataset")

# Check for missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# Basic information about the dataset
print("\nDataset info:")
print(df.info())
print(f"\nDataset shape: {df.shape}")

# Continue with analysis only if we have the necessary columns
if 'Estimated Unemployment Rate (%)' in df.columns:
    # 1. Overall unemployment rate trend over time (if Date column exists)
    if 'Date' in df.columns:
        plt.figure(figsize=(14, 8))
        monthly_avg = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean()
        plt.plot(monthly_avg.index, monthly_avg.values, marker='o', linewidth=2)
        
        # Try to add COVID lockdown line if dates are available
        try:
            plt.axvline(x=pd.to_datetime('2020-03-25'), color='r', linestyle='--', alpha=0.7, label='COVID-19 Lockdown Start')
        except:
            pass
            
        plt.title('Average Unemployment Rate in India Over Time', fontsize=16)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Unemployment Rate (%)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    # 2. Compare pre-COVID and during COVID periods (if Date column exists)
    if 'Date' in df.columns:
        try:
            pre_covid = df[df['Date'] < pd.to_datetime('2020-03-01')]
            during_covid = df[df['Date'] >= pd.to_datetime('2020-03-01')]

            print(f"Pre-COVID average unemployment: {pre_covid['Estimated Unemployment Rate (%)'].mean():.2f}%")
            print(f"During COVID average unemployment: {during_covid['Estimated Unemployment Rate (%)'].mean():.2f}%")
            print(f"Percentage increase: {((during_covid['Estimated Unemployment Rate (%)'].mean() - pre_covid['Estimated Unemployment Rate (%)'].mean()) / pre_covid['Estimated Unemployment Rate (%)'].mean()) * 100:.2f}%")
        except:
            print("Could not calculate COVID comparison due to date issues")

    # 3. Unemployment by region (if Region column exists)
    if 'Region' in df.columns:
        plt.figure(figsize=(14, 10))
        region_avg = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
        region_avg.plot(kind='bar')
        plt.title('Average Unemployment Rate by Region', fontsize=16)
        plt.xlabel('Region', fontsize=12)
        plt.ylabel('Average Unemployment Rate (%)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

    # 4. Rural vs Urban comparison (if Area column exists)
    if 'Area' in df.columns:
        plt.figure(figsize=(10, 6))
        area_avg = df.groupby('Area')['Estimated Unemployment Rate (%)'].mean()
        area_avg.plot(kind='bar')
        plt.title('Average Unemployment Rate: Rural vs Urban', fontsize=16)
        plt.xlabel('Area Type', fontsize=12)
        plt.ylabel('Average Unemployment Rate (%)', fontsize=12)
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.show()

    # 5. Top 5 regions with highest unemployment during COVID (if Region and Date columns exist)
    if 'Region' in df.columns and 'Date' in df.columns:
        try:
            during_covid = df[df['Date'] >= pd.to_datetime('2020-03-01')]
            top5_covid = during_covid.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False).head(5)
            print("\nTop 5 regions with highest unemployment during COVID:")
            print(top5_covid)
        except:
            print("Could not calculate top regions during COVID due to date issues")

    # 6. Unemployment rate distribution
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    sns.histplot(df['Estimated Unemployment Rate (%)'], kde=True)
    plt.title('Distribution of Unemployment Rates')

    plt.subplot(1, 2, 2)
    sns.boxplot(y=df['Estimated Unemployment Rate (%)'])
    plt.title('Boxplot of Unemployment Rates')
    plt.tight_layout()
    plt.show()

    # 7. Correlation heatmap (if all numeric columns exist)
    numeric_cols = []
    if 'Estimated Unemployment Rate (%)' in df.columns:
        numeric_cols.append('Estimated Unemployment Rate (%)')
    if 'Estimated Employed' in df.columns:
        numeric_cols.append('Estimated Employed')
    if 'Estimated Labour Participation Rate (%)' in df.columns:
        numeric_cols.append('Estimated Labour Participation Rate (%)')
    
    if len(numeric_cols) > 1:
        plt.figure(figsize=(8, 6))
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.show()

    # 8. Monthly trends for top 5 most affected regions (if Region and Date columns exist)
    if 'Region' in df.columns and 'Date' in df.columns:
        try:
            during_covid = df[df['Date'] >= pd.to_datetime('2020-03-01')]
            top5_covid = during_covid.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False).head(5)
            top_regions = top5_covid.index.tolist()
            
            plt.figure(figsize=(14, 10))
            for region in top_regions:
                region_data = df[df['Region'] == region]
                monthly_region = region_data.groupby('Date')['Estimated Unemployment Rate (%)'].mean()
                plt.plot(monthly_region.index, monthly_region.values, marker='o', label=region, linewidth=2)

            try:
                plt.axvline(x=pd.to_datetime('2020-03-25'), color='r', linestyle='--', alpha=0.7, label='COVID-19 Lockdown Start')
            except:
                pass
                
            plt.title('Unemployment Trends in Most Affected Regions', fontsize=16)
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Unemployment Rate (%)', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        except:
            print("Could not create trends for top regions due to date issues")

    # 9. Employment and Labor Participation analysis (if Date and other columns exist)
    if 'Date' in df.columns and 'Estimated Employed' in df.columns and 'Estimated Labour Participation Rate (%)' in df.columns:
        try:
            pre_covid = df[df['Date'] < pd.to_datetime('2020-03-01')]
            during_covid = df[df['Date'] >= pd.to_datetime('2020-03-01')]

            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Employment change
            pre_covid_emp = pre_covid['Estimated Employed'].mean()
            during_covid_emp = during_covid['Estimated Employed'].mean()
            employment_change = [(pre_covid_emp, during_covid_emp)]
            x_pos = np.arange(len(employment_change[0]))
            axes[0].bar(x_pos, employment_change[0], color=['blue', 'red'])
            axes[0].set_title('Average Employment: Pre-COVID vs During COVID')
            axes[0].set_ylabel('Number of Employed')
            axes[0].set_xticks(x_pos)
            axes[0].set_xticklabels(['Pre-COVID', 'During COVID'])

            # Labor participation change
            pre_covid_labor = pre_covid['Estimated Labour Participation Rate (%)'].mean()
            during_covid_labor = during_covid['Estimated Labour Participation Rate (%)'].mean()
            labor_change = [(pre_covid_labor, during_covid_labor)]
            axes[1].bar(x_pos, labor_change[0], color=['blue', 'red'])
            axes[1].set_title('Labor Participation Rate: Pre-COVID vs During COVID')
            axes[1].set_ylabel('Labor Participation Rate (%)')
            axes[1].set_xticks(x_pos)
            axes[1].set_xticklabels(['Pre-COVID', 'During COVID'])

            plt.tight_layout()
            plt.show()
        except:
            print("Could not create employment and labor participation analysis due to date issues")

    # 10. Summary statistics
    print("\nSummary Statistics:")
    if 'Date' in df.columns:
        print(f"Time period: {df['Date'].min()} to {df['Date'].max()}")
    if 'Region' in df.columns:
        print(f"Number of regions: {df['Region'].nunique()}")
    print(f"Overall average unemployment rate: {df['Estimated Unemployment Rate (%)'].mean():.2f}%")
    print(f"Minimum unemployment rate: {df['Estimated Unemployment Rate (%)'].min():.2f}%")
    print(f"Maximum unemployment rate: {df['Estimated Unemployment Rate (%)'].max():.2f}%")
    print(f"Standard deviation: {df['Estimated Unemployment Rate (%)'].std():.2f}%")
else:
    print("Error: 'Estimated Unemployment Rate (%)' column not found in the dataset")