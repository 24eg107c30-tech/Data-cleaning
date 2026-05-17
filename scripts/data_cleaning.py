"""
Data Cleaning Functions for Sales Data
This module contains all functions needed to clean and preprocess the sales dataset.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. LOAD DATA
# ============================================
def load_data(filepath):
    """Load CSV data into a pandas DataFrame."""
    df = pd.read_csv(filepath)
    print(f"✓ Data loaded successfully!")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ============================================
# 2. EXPLORE DATA (EDA)
# ============================================
def explore_data(df):
    """Perform initial exploratory data analysis."""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    print("\n📊 Dataset Shape:")
    print(f"   Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    print("\n📋 Column Names & Types:")
    print(df.dtypes)
    
    print("\n❌ Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   No missing values found!")
    else:
        print(missing[missing > 0])
    
    print("\n📈 Basic Statistics:")
    print(df.describe())
    
    print("\n🔍 Duplicate Rows:")
    duplicates = df.duplicated().sum()
    print(f"   Total duplicates: {duplicates}")
    
    print("\n🏷️ Categorical Columns:")
    for col in df.select_dtypes(include=['object']).columns:
        print(f"   {col}: {df[col].nunique()} unique values")
    
    return df


# ============================================
# 3. HANDLE MISSING VALUES
# ============================================
def handle_missing_values(df):
    """Handle missing values in the dataset."""
    print("\n" + "="*60)
    print("HANDLING MISSING VALUES")
    print("="*60)
    
    missing_count = df.isnull().sum().sum()
    if missing_count == 0:
        print("✓ No missing values to handle!")
        return df
    
    # For numeric columns: fill with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"✓ Filled {col} with median")
    
    # For categorical columns: fill with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"✓ Filled {col} with mode")
    
    return df


# ============================================
# 4. REMOVE DUPLICATES
# ============================================
def remove_duplicates(df):
    """Remove duplicate rows."""
    print("\n" + "="*60)
    print("REMOVING DUPLICATES")
    print("="*60)
    
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    
    removed = before - after
    print(f"✓ Removed {removed} duplicate rows")
    print(f"  Remaining rows: {after}")
    
    return df


# ============================================
# 5. HANDLE OUTLIERS
# ============================================
def handle_outliers(df, col, method='iqr'):
    """
    Detect and handle outliers using IQR method.
    Can also cap outliers instead of removing them.
    """
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    
    print(f"  {col}: Found {len(outliers)} outliers")
    
    # Cap outliers instead of removing them (better for business data)
    df[col] = df[col].clip(lower_bound, upper_bound)
    print(f"  ✓ Capped outliers to [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    return df


# ============================================
# 6. DATA TYPE CONVERSION
# ============================================
def convert_data_types(df):
    """Convert columns to appropriate data types."""
    print("\n" + "="*60)
    print("CONVERTING DATA TYPES")
    print("="*60)
    
    # Convert Sale_Date to datetime
    if 'Sale_Date' in df.columns:
        df['Sale_Date'] = pd.to_datetime(df['Sale_Date'])
        print("✓ Converted Sale_Date to datetime")
    
    # Convert numeric columns
    numeric_cols = ['Sales_Amount', 'Quantity_Sold', 'Unit_Cost', 'Unit_Price', 'Discount']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print("✓ Converted numeric columns")
    
    return df


# ============================================
# 7. FEATURE ENGINEERING
# ============================================
def create_features(df):
    """Create new features from existing columns."""
    print("\n" + "="*60)
    print("FEATURE ENGINEERING")
    print("="*60)
    
    # Extract month and year from Sale_Date
    if 'Sale_Date' in df.columns:
        df['Year'] = df['Sale_Date'].dt.year
        df['Month'] = df['Sale_Date'].dt.month
        df['Month_Name'] = df['Sale_Date'].dt.strftime('%B')
        df['Quarter'] = df['Sale_Date'].dt.quarter
        print("✓ Created date features (Year, Month, Month_Name, Quarter)")
    
    # Calculate profit if possible
    if 'Unit_Price' in df.columns and 'Unit_Cost' in df.columns:
        df['Profit_Per_Unit'] = df['Unit_Price'] - df['Unit_Cost']
        df['Total_Profit'] = df['Profit_Per_Unit'] * df['Quantity_Sold']
        print("✓ Created profit features (Profit_Per_Unit, Total_Profit)")
    
    # Calculate discount amount
    if 'Sales_Amount' in df.columns and 'Discount' in df.columns:
        df['Discount_Amount'] = df['Sales_Amount'] * df['Discount']
        print("✓ Created Discount_Amount feature")
    
    return df


# ============================================
# 8. DATA VALIDATION
# ============================================
def validate_data(df):
    """Validate data quality."""
    print("\n" + "="*60)
    print("DATA VALIDATION")
    print("="*60)
    
    issues = []
    
    # Check for negative values where they shouldn't exist
    for col in ['Sales_Amount', 'Quantity_Sold', 'Unit_Cost', 'Unit_Price']:
        if col in df.columns:
            negative = (df[col] < 0).sum()
            if negative > 0:
                issues.append(f"  ⚠️ {col}: {negative} negative values")
    
    # Check for duplicates
    dupes = df.duplicated().sum()
    if dupes > 0:
        issues.append(f"  ⚠️ Found {dupes} duplicate rows")
    
    # Check for missing values
    missing = df.isnull().sum().sum()
    if missing > 0:
        issues.append(f"  ⚠️ Found {missing} missing values")
    
    if issues:
        print("Issues found:")
        for issue in issues:
            print(issue)
    else:
        print("✓ All validation checks passed!")
    
    return df


# ============================================
# 9. SAVE CLEANED DATA
# ============================================
def save_cleaned_data(df, output_path):
    """Save cleaned data to CSV."""
    df.to_csv(output_path, index=False)
    print(f"\n✓ Cleaned data saved to: {output_path}")
    print(f"  Final shape: {df.shape[0]} rows × {df.shape[1]} columns")


# ============================================
# MAIN PIPELINE
# ============================================
def clean_data_pipeline(input_path, output_path):
    """Execute the complete data cleaning pipeline."""
    print("\n" + "="*60)
    print("🚀 STARTING DATA CLEANING PIPELINE")
    print("="*60)
    
    # Load data
    df = load_data(input_path)
    
    # Explore
    df = explore_data(df)
    
    # Clean
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    
    # Handle outliers for numeric columns
    print("\n" + "="*60)
    print("HANDLING OUTLIERS")
    print("="*60)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df = handle_outliers(df, col)
    
    # Convert types
    df = convert_data_types(df)
    
    # Create features
    df = create_features(df)
    
    # Validate
    df = validate_data(df)
    
    # Save
    save_cleaned_data(df, output_path)
    
    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETE!")
    print("="*60)
    
    return df


# ============================================
# QUICK START
# ============================================
if __name__ == "__main__":
    input_file = r"../data/raw/sales_data.csv"
    output_file = r"../data/processed/sales_data_cleaned.csv"
    
    df_cleaned = clean_data_pipeline(input_file, output_file)
    print("\n📊 Cleaned data preview:")
    print(df_cleaned.head(10))
