# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# ============================================================================
# Step 1: Load the datasets
# ============================================================================

df_pos_transactions = pd.read_csv('pos_transactions_header_1000_v2.csv')
df_products = pd.read_csv('pos_products_1000.csv')
df_loyalty_activity = pd.read_csv('loyalty_points_activity_2000.csv')
df_online_orders = pd.read_csv('online_orders_2000.csv')
df_online_customers = pd.read_csv('online_customers_2000.csv')
df_loyalty_members = pd.read_csv('loyalty_members_2000.csv')

# ============================================================================
# Step 2: Data Cleaning and Transformation
# ============================================================================

# 2.1 Clean POS Transactions
# Parse datetime
df_pos_transactions['trans_datetime'] = pd.to_datetime(df_pos_transactions['trans_datetime'], format='%d/%m/%Y %H:%M', errors='coerce')

# Handle missing loyalty_member_id (treat empty as non-member)
df_pos_transactions['loyalty_member_id'] = df_pos_transactions['loyalty_member_id'].replace('', pd.NA)

# Add a channel column for comparison
df_pos_transactions['channel'] = 'In-Store'

# Extract time components
df_pos_transactions['year'] = df_pos_transactions['trans_datetime'].dt.year
df_pos_transactions['month'] = df_pos_transactions['trans_datetime'].dt.month
df_pos_transactions['day_of_week'] = df_pos_transactions['trans_datetime'].dt.dayofweek
df_pos_transactions['hour'] = df_pos_transactions['trans_datetime'].dt.hour

# 2.2 Clean Products
# No major cleaning needed, but ensure numeric types
df_products['unit_cost'] = pd.to_numeric(df_products['unit_cost'], errors='coerce')
df_products['list_price'] = pd.to_numeric(df_products['list_price'], errors='coerce')

# Calculate potential margin (list_price - unit_cost)
df_products['margin'] = df_products['list_price'] - df_products['unit_cost']

# 2.3 Clean Loyalty Points Activity
# Parse activity_datetime
df_loyalty_activity['activity_datetime'] = pd.to_datetime(df_loyalty_activity['activity_datetime'], format='%d/%m/%Y %H:%M', errors='coerce')

# Ensure points are numeric
df_loyalty_activity['points'] = pd.to_numeric(df_loyalty_activity['points'], errors='coerce')

# 2.4 Clean Online Orders
# Parse order_datetime
df_online_orders['order_datetime'] = pd.to_datetime(df_online_orders['order_datetime'], errors='coerce')

# Handle missing store_id (for delivery, it's NaN)
df_online_orders['store_id'] = df_online_orders['store_id'].fillna(-1)  # Use -1 for non-store specific

# Add channel column
df_online_orders['channel'] = 'Online'

# Extract time components
df_online_orders['year'] = df_online_orders['order_datetime'].dt.year
df_online_orders['month'] = df_online_orders['order_datetime'].dt.month
df_online_orders['day_of_week'] = df_online_orders['order_datetime'].dt.dayofweek
df_online_orders['hour'] = df_online_orders['order_datetime'].dt.hour

# 2.5 Clean Online Customers
# Link to loyalty members via loyalty_member_id
df_online_customers['loyalty_member_id'] = df_online_customers['loyalty_member_id'].replace('', pd.NA)

# 2.6 Clean Loyalty Members
# Parse enrolment_date and date_of_birth
df_loyalty_members['enrolment_date'] = pd.to_datetime(df_loyalty_members['enrolment_date'], format='%d/%m/%Y', errors='coerce')
df_loyalty_members['date_of_birth'] = pd.to_datetime(df_loyalty_members['date_of_birth'], format='%d/%m/%Y', errors='coerce')

# Standardize column names
df_pos_transactions = df_pos_transactions.rename(columns={'trans_datetime': 'datetime'})
df_online_orders = df_online_orders.rename(columns={'order_datetime': 'datetime'})

# Add missing columns to online orders
df_online_orders['payment_type'] = pd.NA

# Merge online orders with customers to get loyalty info
df_online_orders = df_online_orders.merge(
    df_online_customers[['online_customer_id', 'loyalty_member_id']],
    on='online_customer_id',
    how='left'
)

# ============================================================================
# Step 3: Data Integration
# ============================================================================

# Define common columns for combining datasets
common_cols = [
    'store_id',
    'datetime',
    'payment_type',
    'loyalty_member_id',
    'channel',
    'year',
    'month',
    'day_of_week',
    'hour'
]

# Combine POS and online sales data
df_all_sales = pd.concat(
    [
        df_pos_transactions[common_cols],
        df_online_orders[common_cols]
    ],
    ignore_index=True
)

df_all_sales['is_member'] = df_all_sales['loyalty_member_id'].notna()

# 3.2 Integrate loyalty activity with members
df_loyalty = pd.merge(df_loyalty_activity, df_loyalty_members, on='loyalty_member_id', how='left')

# 3.3 Integrate online customers with loyalty members (for member analysis)
df_online_customers = pd.merge(df_online_customers, df_loyalty_members, on='loyalty_member_id', how='left', suffixes=('_cust', '_member'))

# ============================================================================
# Step 4: Data Analytics to Answer Questions
# ============================================================================

print("="*80)
print("QUESTION 1: How do in-store vs online sales compare by time, product, and location?")
print("="*80)

# Note: No product links in transactions, so product comparison is not possible directly. We'll compare transaction volumes.
# By time (month), location (store_id)

# 4.1 By Time (Monthly transaction counts)
monthly_sales = df_all_sales.groupby(['channel', 'year', 'month']).size().reset_index(name='transaction_count')
plt.figure(figsize=(12, 6))
sns.lineplot(data=monthly_sales, x='month', y='transaction_count', hue='channel', style='year')
plt.title('In-Store vs Online Transactions by Month', fontsize=14, fontweight='bold')
plt.xlabel('Month', fontsize=12)
plt.ylabel('Transaction Count', fontsize=12)
plt.legend(title='Channel', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('question1_monthly_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# By Day of Week
dow_sales = df_all_sales.groupby(['channel', 'day_of_week']).size().reset_index(name='transaction_count')
day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
dow_sales['day_name'] = dow_sales['day_of_week'].map(lambda x: day_names[x] if pd.notna(x) else 'Unknown')

plt.figure(figsize=(12, 6))
sns.barplot(data=dow_sales, x='day_of_week', y='transaction_count', hue='channel', palette='Set2')
plt.title('In-Store vs Online Transactions by Day of Week', fontsize=14, fontweight='bold')
plt.xlabel('Day of Week (0=Monday, 6=Sunday)', fontsize=12)
plt.ylabel('Transaction Count', fontsize=12)
plt.xticks(range(7), day_names)
plt.legend(title='Channel', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('question1_day_of_week_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# By Hour
hour_sales = df_all_sales.groupby(['channel', 'hour']).size().reset_index(name='transaction_count')
plt.figure(figsize=(12, 6))
sns.lineplot(data=hour_sales, x='hour', y='transaction_count', hue='channel', marker='o', linewidth=2.5, markersize=8)
plt.title('In-Store vs Online Transactions by Hour of Day', fontsize=14, fontweight='bold')
plt.xlabel('Hour of Day (24-hour format)', fontsize=12)
plt.ylabel('Transaction Count', fontsize=12)
plt.legend(title='Channel', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('question1_hourly_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# By Location (Store ID) - Note: Online may have store_id for pickup
location_sales = df_all_sales.groupby(['channel', 'store_id']).size().reset_index(name='transaction_count')
plt.figure(figsize=(12, 6))
sns.barplot(data=location_sales, x='store_id', y='transaction_count', hue='channel', palette='Set2')
plt.title('In-Store vs Online Transactions by Store ID\n(Store ID -1 represents online delivery/no store)', fontsize=14, fontweight='bold')
plt.xlabel('Store ID', fontsize=12)
plt.ylabel('Transaction Count', fontsize=12)
plt.legend(title='Channel', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('question1_location_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Product Comparison: Not possible without line items. Output a note.
print("\nNote: Product-level sales comparison not possible as transaction line items are missing in the dataset.")
print()

# ============================================================================
# QUESTION 2: How does the loyalty programme affect customer spend, visit frequency, and channel preference?
# ============================================================================

print("="*80)
print("QUESTION 2: How does the loyalty programme affect customer spend, visit frequency, and channel preference?")
print("="*80)

# Note: No spend amounts, so use transaction count as proxy for spend/visit frequency.
# Visit frequency: Number of transactions per member vs non-member.
# Channel preference: Proportion of in-store vs online for members vs non-members.

# 4.2 Customer Visit Frequency (Transactions per customer)
# Members: avg transactions per member
pos_member_txns = (
    df_pos_transactions[df_pos_transactions['loyalty_member_id'].notna()]
    .groupby('loyalty_member_id')
    .size()
    .mean()
)

# Non-members: total transaction count (no unique customer ID)
pos_non_member_txns = df_pos_transactions['loyalty_member_id'].isna().sum()

print("\nPOS Transactions Analysis:")
print(f"Average POS transactions per member: {round(pos_member_txns, 2)}")
print(f"Total POS non-member transactions: {pos_non_member_txns}")

# Better: For members, use unique loyalty_member_id and count transactions.
member_txns = df_all_sales[df_all_sales['is_member']].groupby('loyalty_member_id').size()
avg_member_freq = member_txns.mean()
total_non_member_txns = df_all_sales[~df_all_sales['is_member']].shape[0]

print(f"\nCombined Sales Analysis:")
print(f"Average transactions per loyalty member: {round(avg_member_freq, 2)}")
print(f"Total non-member transactions: {total_non_member_txns} (frequency not directly comparable without unique IDs)")

# Channel Preference for Members vs Non-Members
channel_pref = df_all_sales.groupby(['is_member', 'channel']).size().unstack(fill_value=0)
channel_pref_pct = channel_pref.div(channel_pref.sum(axis=1), axis=0) * 100  # Percentage

print("\nChannel Preference (%):")
print(channel_pref_pct)
print()

# Plot Channel Preference
channel_pref_pct.plot(kind='bar', stacked=True, figsize=(10, 6), color=['#3498db', '#e74c3c'], edgecolor='black', linewidth=1.2)
plt.title('Channel Preference for Members vs Non-Members', fontsize=14, fontweight='bold')
plt.ylabel('Percentage (%)', fontsize=12)
plt.xlabel('Customer Type', fontsize=12)
plt.xticks([0, 1], ['Non-Member', 'Member'], rotation=0)
plt.legend(title='Channel', fontsize=10, labels=['In-Store', 'Online'])
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('question2_channel_preference.png', dpi=300, bbox_inches='tight')
plt.show()

# Loyalty Effect via Points: Total points earned/redeemed
points_summary = df_loyalty_activity.groupby('activity_type')['points'].sum()
print("Loyalty Points Summary:")
print(points_summary)
print()

# Visualize Points Activity
plt.figure(figsize=(10, 6))
points_summary.plot(kind='bar', color=['#f39c12', '#27ae60', '#e74c3c'], edgecolor='black', linewidth=1.2)
plt.title('Loyalty Points Activity Summary', fontsize=14, fontweight='bold')
plt.xlabel('Activity Type', fontsize=12)
plt.ylabel('Total Points', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('question2_points_summary.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# QUESTION 3: Which products and stores are most profitable, and which need attention?
# ============================================================================

print("="*80)
print("QUESTION 3: Which products and stores are most profitable, and which need attention?")
print("="*80)

# Products: Use margin as profitability proxy (since no sales quantity)
df_products_sorted = df_products.sort_values('margin', ascending=False)

print("\nTop 10 Most Profitable Products (by Margin):")
print(df_products_sorted[['product_id', 'product_name', 'category', 'margin']].head(10))
print()

print("Bottom 10 Least Profitable Products (by Margin):")
print(df_products_sorted[['product_id', 'product_name', 'category', 'margin']].tail(10))
print()

# Plot top/bottom products
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Top 10 Products
top_10 = df_products_sorted.head(10)
sns.barplot(data=top_10, x='product_id', y='margin', ax=ax1, palette='viridis', edgecolor='black', linewidth=1)
ax1.set_title('Top 10 Products by Margin', fontsize=14, fontweight='bold')
ax1.set_xlabel('Product ID', fontsize=12)
ax1.set_ylabel('Margin (List Price - Unit Cost)', fontsize=12)
ax1.tick_params(axis='x', rotation=45)
ax1.grid(axis='y', alpha=0.3)

# Bottom 10 Products
bottom_10 = df_products_sorted.tail(10)
sns.barplot(data=bottom_10, x='product_id', y='margin', ax=ax2, palette='plasma', edgecolor='black', linewidth=1)
ax2.set_title('Bottom 10 Products by Margin (Need Attention)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Product ID', fontsize=12)
ax2.set_ylabel('Margin (List Price - Unit Cost)', fontsize=12)
ax2.tick_params(axis='x', rotation=45)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('question3_product_profitability.png', dpi=300, bbox_inches='tight')
plt.show()

# Stores: Use transaction count as profitability proxy
store_txns = df_all_sales.groupby('store_id').size().reset_index(name='transaction_count').sort_values('transaction_count', ascending=False)

print("\nMost Profitable Stores (by Transaction Count):")
print(store_txns.head())
print()

print("Stores Needing Attention (Lowest Transaction Count):")
print(store_txns.tail())
print()

# Plot Store Performance
plt.figure(figsize=(12, 6))
sns.barplot(data=store_txns, x='store_id', y='transaction_count', palette='coolwarm', edgecolor='black', linewidth=1.2)
plt.title('Transactions by Store\n(Store ID -1 represents online delivery/no store)', fontsize=14, fontweight='bold')
plt.xlabel('Store ID', fontsize=12)
plt.ylabel('Transaction Count', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('question3_store_performance.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional Analysis: Category-wise Margin Analysis
category_margin = df_products.groupby('category')['margin'].agg(['mean', 'min', 'max', 'count']).sort_values('mean', ascending=False)
print("\nCategory-wise Margin Analysis:")
print(category_margin)
print()

# Visualize Category Performance
plt.figure(figsize=(12, 6))
category_margin_sorted = df_products.groupby('category')['margin'].mean().sort_values(ascending=False)
sns.barplot(x=category_margin_sorted.index, y=category_margin_sorted.values, palette='Set2', edgecolor='black', linewidth=1.2)
plt.title('Average Margin by Product Category', fontsize=14, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Average Margin', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('question3_category_margin.png', dpi=300, bbox_inches='tight')
plt.show()

print("="*80)
print("Analysis Complete!")
print("="*80)


