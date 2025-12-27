# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

# Set style for aesthetically pleasing plots targeted at business stakeholders
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Load the datasets
df_pos = pd.read_csv('pos_transactions_header_1000_v2.csv')
df_online = pd.read_csv('online_orders_2000.csv')
df_products = pd.read_csv('pos_products_1000.csv')
df_loyalty_activity = pd.read_csv('loyalty_points_activity_2000.csv')
df_online_customers = pd.read_csv('online_customers_2000.csv')

# Data Preparation

# POS Transactions
df_pos['trans_datetime'] = pd.to_datetime(df_pos['trans_datetime'], format='%d/%m/%Y %H:%M')
df_pos['channel'] = 'In-Store (' + df_pos['order_channel'] + ')'
df_pos['date'] = df_pos['trans_datetime'].dt.date
df_pos['month'] = df_pos['trans_datetime'].dt.to_period('M')
df_pos['is_loyalty'] = df_pos['loyalty_member_id'].notna()

# Online Orders - Filter to Completed/Preparing/Placed as proxy for sales (exclude Cancelled)
completed_status = ['Completed', 'Preparing', 'Placed']
df_online = df_online[df_online['order_status'].isin(completed_status)].copy()
df_online['order_datetime'] = pd.to_datetime(df_online['order_datetime'])
df_online['channel'] = 'Online (' + df_online['fulfilment_type'] + ')'
df_online['date'] = df_online['order_datetime'].dt.date
df_online['month'] = df_online['order_datetime'].dt.to_period('M')
df_online['store_id'] = df_online['store_id'].fillna(0).astype(int)  # 0 for pure delivery/no store

# Merge online with customers to get loyalty info
df_online = df_online.merge(df_online_customers[['online_customer_id', 'loyalty_member_id']], 
                            on='online_customer_id', how='left')
df_online['is_loyalty'] = df_online['loyalty_member_id'].notna()

# Combined Sales Data (transaction count as sales volume proxy)
df_pos_sales = df_pos[['store_id', 'month', 'channel', 'is_loyalty']].copy()
df_pos_sales['transactions'] = 1

df_online_sales = df_online[['store_id', 'month', 'channel', 'is_loyalty']].copy()
df_online_sales['transactions'] = 1

df_sales = pd.concat([df_pos_sales, df_online_sales], ignore_index=True)

# Aggregate for visualizations
# 1. Sales by Channel, Store, Time (Monthly)
sales_summary = df_sales.groupby(['month', 'channel', 'store_id'])['transactions'].sum().reset_index()
sales_channel_time = df_sales.groupby(['month', 'channel'])['transactions'].sum().reset_index()
sales_store = df_sales.groupby(['store_id', 'channel'])['transactions'].sum().reset_index()

# Convert period to datetime for plotting
sales_channel_time['month'] = sales_channel_time['month'].astype(str)
sales_channel_time['month'] = pd.to_datetime(sales_channel_time['month'])
sales_channel_time = sales_channel_time.sort_values('month')

# VISUALISATION 1: Sales by Channel, Store, Product, and Time
# Note: Product-level transaction data is not available in the dataset, so we focus on channel, store, and time dimensions
# Multi-panel figure for business dashboard feel

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.4, left=0.08, right=0.95, top=0.94, bottom=0.06)

# 1a: Sales by Channel and Time (Line Chart)
ax1 = fig.add_subplot(gs[0, :])

sns.lineplot(
    data=sales_channel_time,
    x='month',
    y='transactions',
    hue='channel',
    marker='o',
    markersize=8,
    linewidth=2.5,
    ax=ax1
)

ax1.set_title(
    'Monthly Sales Volume by Channel (In-Store vs Online - Transaction Count)',
    fontsize=16,
    fontweight='bold',
    pad=15
)
ax1.set_xlabel('Month', fontsize=13, fontweight='bold')
ax1.set_ylabel('Number of Transactions', fontsize=13, fontweight='bold')
ax1.legend(title='Channel', fontsize=11, title_fontsize=12, loc='best', framealpha=0.9)
ax1.tick_params(axis='x', rotation=45, labelsize=10)
ax1.tick_params(axis='y', labelsize=10)
ax1.grid(True, alpha=0.3)

# Format x-axis dates
import matplotlib.dates as mdates
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator())

# 1b: Sales by Store and Channel (Bar Chart)
ax2 = fig.add_subplot(gs[1, 0])

# Shorten channel names for better display
sales_store_display = sales_store.copy()
sales_store_display['channel_short'] = sales_store_display['channel'].str.replace('In-Store (', 'IS-').str.replace('Online (', 'OL-').str.replace(')', '')

sns.barplot(data=sales_store_display, x='store_id', y='transactions', hue='channel_short', ax=ax2, palette='husl')
ax2.set_title('Total Sales Volume by Store and Channel', fontsize=14, fontweight='bold', pad=12)
ax2.set_xlabel('Store ID (0 = Online Delivery/No Store)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Number of Transactions', fontsize=12, fontweight='bold')
ax2.legend(title='Channel', fontsize=10, title_fontsize=11, loc='upper left', framealpha=0.9)
ax2.tick_params(axis='both', labelsize=10)
ax2.grid(axis='y', alpha=0.3)

# 1c: Sales Heatmap by Channel and Store
ax3 = fig.add_subplot(gs[1, 1])
sales_pivot = sales_store.pivot(index='store_id', columns='channel', values='transactions').fillna(0)

# Shorten channel names for heatmap
sales_pivot.columns = [col.replace('In-Store (', 'IS-').replace('Online (', 'OL-').replace(')', '') for col in sales_pivot.columns]

sns.heatmap(sales_pivot, annot=True, fmt='g', cmap='YlOrRd', ax=ax3, 
            cbar_kws={'label': 'Transactions', 'shrink': 0.8}, 
            annot_kws={'fontsize': 9})
ax3.set_title('Sales Heatmap: Store vs Channel', fontsize=14, fontweight='bold', pad=12)
ax3.set_xlabel('Channel', fontsize=12, fontweight='bold')
ax3.set_ylabel('Store ID', fontsize=12, fontweight='bold')
ax3.tick_params(axis='both', labelsize=10)

# 1d: Channel Distribution Pie Chart
ax4 = fig.add_subplot(gs[2, 0])
channel_totals = sales_channel_time.groupby('channel')['transactions'].sum()
colors = sns.color_palette("husl", len(channel_totals))

# Shorten labels for pie chart
short_labels = [label.replace('In-Store (', 'IS-').replace('Online (', 'OL-').replace(')', '') for label in channel_totals.index]

wedges, texts, autotexts = ax4.pie(channel_totals.values, labels=short_labels, autopct='%1.1f%%', 
                                    startangle=90, colors=colors, textprops={'fontsize': 10})
ax4.set_title('Overall Sales Distribution by Channel', fontsize=14, fontweight='bold', pad=12)

# Make percentage text bold
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(10)

# 1e: Time Series by Store (Top Stores)
ax5 = fig.add_subplot(gs[2, 1])
store_totals = df_sales.groupby('store_id')['transactions'].sum().sort_values(ascending=False).head(5)
top_stores = store_totals.index.tolist()
sales_top_stores = df_sales[df_sales['store_id'].isin(top_stores)].copy()
sales_top_stores['month'] = sales_top_stores['month'].astype(str)
sales_top_stores['month'] = pd.to_datetime(sales_top_stores['month'])
sales_top_stores_time = sales_top_stores.groupby(['month', 'store_id'])['transactions'].sum().reset_index()

colors_stores = sns.color_palette("husl", len(top_stores))
for idx, store in enumerate(top_stores):
    store_data = sales_top_stores_time[sales_top_stores_time['store_id'] == store]
    ax5.plot(store_data['month'], store_data['transactions'], marker='o', label=f'Store {store}', 
             linewidth=2.5, markersize=8, color=colors_stores[idx])

ax5.set_title('Monthly Sales Trends: Top 5 Stores', fontsize=14, fontweight='bold', pad=12)
ax5.set_xlabel('Month', fontsize=12, fontweight='bold')
ax5.set_ylabel('Number of Transactions', fontsize=12, fontweight='bold')
ax5.legend(title='Store ID', fontsize=10, title_fontsize=11, loc='best', framealpha=0.9)
ax5.tick_params(axis='x', rotation=45, labelsize=10)
ax5.tick_params(axis='y', labelsize=10)
ax5.grid(True, alpha=0.3)
ax5.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax5.xaxis.set_major_locator(mdates.MonthLocator())

plt.suptitle('VISUALISATION 1: Sales by Channel, Store, and Time\n(Note: Product-level data not available in transaction dataset)', 
             fontsize=18, fontweight='bold', y=0.98)
plt.savefig('visualisation_1_sales_by_channel_store_time.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

# VISUALISATION 2: Loyalty vs Non-Loyalty Customer Behaviour

# Prepare loyalty behavior data
loyalty_channel = df_sales.groupby(['is_loyalty', 'channel'])['transactions'].sum().reset_index()
loyalty_channel['loyalty_status'] = loyalty_channel['is_loyalty'].map({True: 'Loyalty Member', False: 'Non-Loyalty Customer'})

# Loyalty points activity analysis
df_loyalty_activity['activity_datetime'] = pd.to_datetime(df_loyalty_activity['activity_datetime'], format='%d/%m/%Y %H:%M')
df_loyalty_activity['month'] = df_loyalty_activity['activity_datetime'].dt.to_period('M')
df_loyalty_activity['month'] = df_loyalty_activity['month'].astype(str)
df_loyalty_activity['month'] = pd.to_datetime(df_loyalty_activity['month'])
points_monthly = df_loyalty_activity.groupby(['month', 'activity_type'])['points'].sum().reset_index()

# Customer transaction frequency
loyalty_trans_freq = df_sales.groupby('is_loyalty')['transactions'].sum().reset_index()
loyalty_trans_freq['loyalty_status'] = loyalty_trans_freq['is_loyalty'].map({True: 'Loyalty Member', False: 'Non-Loyalty Customer'})

# Store preference by loyalty status
loyalty_store = df_sales.groupby(['is_loyalty', 'store_id'])['transactions'].sum().reset_index()
loyalty_store['loyalty_status'] = loyalty_store['is_loyalty'].map({True: 'Loyalty Member', False: 'Non-Loyalty Customer'})

fig2 = plt.figure(figsize=(20, 14))
gs2 = fig2.add_gridspec(3, 2, hspace=0.4, wspace=0.4, left=0.08, right=0.95, top=0.94, bottom=0.06)

# 2a: Transaction Distribution by Loyalty Status and Channel (Stacked Bar)
ax1 = fig2.add_subplot(gs2[0, :])
loyalty_pivot = loyalty_channel.pivot(index='channel', columns='loyalty_status', values='transactions').fillna(0)

# Shorten channel names
loyalty_pivot.index = [idx.replace('In-Store (', 'IS-').replace('Online (', 'OL-').replace(')', '') for idx in loyalty_pivot.index]

loyalty_pivot.plot(kind='bar', stacked=True, ax=ax1, color=['#FF6B6B', '#4ECDC4'], width=0.7)
ax1.set_title('Transaction Distribution: Loyalty vs Non-Loyalty by Channel', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('Channel', fontsize=13, fontweight='bold')
ax1.set_ylabel('Number of Transactions', fontsize=13, fontweight='bold')
ax1.legend(title='Customer Type', fontsize=11, title_fontsize=12, loc='upper left', framealpha=0.9)
ax1.tick_params(axis='x', rotation=45, labelsize=11)
ax1.tick_params(axis='y', labelsize=10)
ax1.grid(axis='y', alpha=0.3)

# 2b: Overall Transaction Comparison (Pie Chart)
ax2 = fig2.add_subplot(gs2[1, 0])
colors_loyalty = ['#4ECDC4', '#FF6B6B']  # Loyalty Member first, then Non-Loyalty
wedges2, texts2, autotexts2 = ax2.pie(loyalty_trans_freq['transactions'], labels=loyalty_trans_freq['loyalty_status'], 
        autopct='%1.1f%%', startangle=90, colors=colors_loyalty, textprops={'fontsize': 11})
ax2.set_title('Overall Transaction Share:\nLoyalty vs Non-Loyalty', fontsize=14, fontweight='bold', pad=12)

for autotext in autotexts2:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

# 2c: Loyalty Points Activity Over Time
ax3 = fig2.add_subplot(gs2[1, 1])
activity_types = points_monthly['activity_type'].unique()
colors_activity = sns.color_palette("husl", len(activity_types))

for idx, activity_type in enumerate(activity_types):
    activity_data = points_monthly[points_monthly['activity_type'] == activity_type].sort_values('month')
    ax3.plot(activity_data['month'], activity_data['points'], marker='o', label=activity_type, 
             linewidth=2.5, markersize=8, color=colors_activity[idx])

ax3.set_title('Loyalty Points Activity Over Time', fontsize=14, fontweight='bold', pad=12)
ax3.set_xlabel('Month', fontsize=12, fontweight='bold')
ax3.set_ylabel('Points', fontsize=12, fontweight='bold')
ax3.legend(title='Activity Type', fontsize=10, title_fontsize=11, loc='best', framealpha=0.9)
ax3.tick_params(axis='x', rotation=45, labelsize=10)
ax3.tick_params(axis='y', labelsize=10)
ax3.grid(axis='y', alpha=0.3)
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax3.xaxis.set_major_locator(mdates.MonthLocator())

# 2d: Store Preference by Loyalty Status
ax4 = fig2.add_subplot(gs2[2, 0])
loyalty_member_stores = loyalty_store[loyalty_store['is_loyalty'] == True].sort_values('store_id')
non_loyalty_stores = loyalty_store[loyalty_store['is_loyalty'] == False].sort_values('store_id')

stores_list = sorted(loyalty_store['store_id'].unique())
loyalty_values = []
non_loyalty_values = []

for s in stores_list:
    loyalty_val = loyalty_member_stores[loyalty_member_stores['store_id'] == s]['transactions'].values
    loyalty_values.append(loyalty_val[0] if len(loyalty_val) > 0 else 0)
    
    non_loyalty_val = non_loyalty_stores[non_loyalty_stores['store_id'] == s]['transactions'].values
    non_loyalty_values.append(non_loyalty_val[0] if len(non_loyalty_val) > 0 else 0)

x_pos = np.arange(len(stores_list))
width = 0.35

ax4.bar(x_pos - width/2, loyalty_values, width, label='Loyalty Member', color='#4ECDC4', alpha=0.8)
ax4.bar(x_pos + width/2, non_loyalty_values, width, label='Non-Loyalty Customer', color='#FF6B6B', alpha=0.8)
ax4.set_title('Store Preference by Customer Type', fontsize=14, fontweight='bold', pad=12)
ax4.set_xlabel('Store ID', fontsize=12, fontweight='bold')
ax4.set_ylabel('Number of Transactions', fontsize=12, fontweight='bold')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(stores_list, fontsize=11)
ax4.legend(title='Customer Type', fontsize=10, title_fontsize=11, loc='best', framealpha=0.9)
ax4.tick_params(axis='y', labelsize=10)
ax4.grid(axis='y', alpha=0.3)

# 2e: Channel Preference Percentage by Loyalty Status
ax5 = fig2.add_subplot(gs2[2, 1])
loyalty_percentage_list = []
for status in loyalty_channel['loyalty_status'].unique():
    status_data = loyalty_channel[loyalty_channel['loyalty_status'] == status]
    total = status_data['transactions'].sum()
    for _, row in status_data.iterrows():
        loyalty_percentage_list.append({
            'loyalty_status': row['loyalty_status'],
            'channel': row['channel'],
            'percentage': (row['transactions'] / total) * 100
        })
loyalty_percentage_df = pd.DataFrame(loyalty_percentage_list)
loyalty_percentage_pivot = loyalty_percentage_df.pivot(index='channel', columns='loyalty_status', values='percentage').fillna(0)

# Shorten channel names
loyalty_percentage_pivot.index = [idx.replace('In-Store (', 'IS-').replace('Online (', 'OL-').replace(')', '') 
                                    for idx in loyalty_percentage_pivot.index]

loyalty_percentage_pivot.plot(kind='barh', ax=ax5, color=['#FF6B6B', '#4ECDC4'], width=0.7, alpha=0.8)
ax5.set_title('Channel Preference:\nPercentage by Customer Type', fontsize=14, fontweight='bold', pad=12)
ax5.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Channel', fontsize=12, fontweight='bold')
ax5.legend(title='Customer Type', fontsize=10, title_fontsize=11, loc='best', framealpha=0.9)
ax5.tick_params(axis='both', labelsize=10)
ax5.grid(axis='x', alpha=0.3)

plt.suptitle('VISUALISATION 2: Loyalty vs Non-Loyalty Customer Behaviour', 
             fontsize=18, fontweight='bold', y=0.98)
plt.savefig('visualisation_2_loyalty_vs_non_loyalty.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print("Visualisations completed successfully!")
print("\nSummary Statistics:")
print("\n1. Sales by Channel:")
print(sales_channel_time.groupby('channel')['transactions'].sum())
print("\n2. Loyalty vs Non-Loyalty Transaction Count:")
print(loyalty_trans_freq[['loyalty_status', 'transactions']])
print("\n3. Total Transactions:", df_sales['transactions'].sum())