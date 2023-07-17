import pandas as pd
import os
from .data_generator import generate_sample_data

def load_data(data_source='generate', file_path=None, **kwargs):
    """
    Load data from various sources

    Parameters:
    data_source (str): 'generate', 'csv', 'excel', 'database'
    file_path (str): Path to file if using csv/excel
    **kwargs: Additional arguments for data generation

    Returns:
    pd.DataFrame: Loaded data
    """
    if data_source == 'generate':
        print("Generating sample data...")
        return generate_sample_data(**kwargs)
    elif data_source == 'csv' and file_path:
        print(f"Loading data from CSV: {file_path}")
        return pd.read_csv(file_path)
    elif data_source == 'excel' and file_path:
        print(f"Loading data from Excel: {file_path}")
        return pd.read_excel(file_path)
    else:
        raise ValueError("Invalid data source or missing file path")
