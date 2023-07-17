import matplotlib.pyplot as plt
import seaborn as sns
from config import PLOT_STYLE, COLORS

def setup_visualization():
    plt.style.use(PLOT_STYLE)
    sns.set_palette("husl")

def exploratory_data_analysis(df):
    """
    Comprehensive EDA to understand the data patterns

    Parameters:
    df (pd.DataFrame): Input data for analysis
    """
    print("Performing Exploratory Data Analysis...")

    setup_visualization()

    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Average daily demand: {df['demand'].mean():.2f}")
    print(f"Total stores: {df['store_id'].nunique()}")
    print(f"Total items: {df['item_id'].nunique()}")

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Demand Forecasting - Exploratory Data Analysis', fontsize=16)

    axes[0, 0].hist(df['demand'], bins=50, alpha=0.7, color=COLORS['primary'], edgecolor='black')
    axes[0, 0].set_title('Distribution of Daily Demand')
    axes[0, 0].set_xlabel('Demand (units)')
    axes[0, 0].set_ylabel('Frequency')

    monthly_demand = df.groupby('month')['demand'].mean()
    axes[0, 1].plot(monthly_demand.index, monthly_demand.values, marker='o',
                   linewidth=2, color=COLORS['secondary'])
    axes[0, 1].set_title('Seasonal Demand Patterns')
    axes[0, 1].set_xlabel('Month')
    axes[0, 1].set_ylabel('Average Demand')
    axes[0, 1].set_xticks(range(1, 13))

    weekly_demand = df.groupby('day_of_week')['demand'].mean()
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    axes[1, 0].bar(days, weekly_demand.values, color=COLORS['accent'], alpha=0.8)
    axes[1, 0].set_title('Weekly Demand Patterns')
    axes[1, 0].set_xlabel('Day of Week')
    axes[1, 0].set_ylabel('Average Demand')

    sample_data = df[(df['store_id'] == 1) & (df['item_id'] == 1)].head(90)
    axes[1, 1].plot(sample_data['date'], sample_data['demand'], linewidth=1.5, color=COLORS['primary'])
    axes[1, 1].set_title('Demand Time Series (Store 1, Item 1 - First 90 days)')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Demand')
    axes[1, 1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('eda_results.png', dpi=300, bbox_inches='tight')
    plt.show()
