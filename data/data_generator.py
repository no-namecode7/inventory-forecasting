import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data(n_stores=5, n_items=25, days=730):
    """
    Generate realistic sample retail data for demonstration

    Parameters:
    n_stores (int): Number of stores to generate data for
    n_items (int): Number of items to generate data for
    days (int): Number of days of data to generate

    Returns:
    pd.DataFrame: Generated retail data
    """
    print("Generating sample retail data...")

    np.random.seed(42)

    start_date = datetime(2022, 1, 1)
    dates = [start_date + timedelta(days=x) for x in range(days)]

    data = []

    for store_id in range(1, n_stores + 1):
        for item_id in range(1, n_items + 1):
            base_demand = np.random.randint(20, 200)

            for i, date in enumerate(dates):
                seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * date.month / 12)

                weekly_factor = 1.2 if date.weekday() >= 5 else 1.0

                noise = np.random.normal(0, 0.1)

                demand = int(base_demand * seasonal_factor * weekly_factor * (1 + noise))
                demand = max(0, demand)  # Ensure non-negative

                base_price = np.random.uniform(10, 100)
                price = base_price * np.random.uniform(0.8, 1.2)

                data.append({
                    'date': date,
                    'store_id': store_id,
                    'item_id': item_id,
                    'demand': demand,
                    'price': round(price, 2),
                    'day_of_week': date.weekday(),
                    'month': date.month,
                    'is_weekend': 1 if date.weekday() >= 5 else 0,
                    'is_holiday': 1 if date.month == 12 and date.day >= 20 else 0
                })

    df = pd.DataFrame(data)
    print(f"Generated {len(df):,} records across {n_stores} stores and {n_items} items")
    return df

if __name__ == "__main__":
    sample_data = generate_sample_data()
    print(sample_data.head())
