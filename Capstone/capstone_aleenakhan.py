"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Aleena Khan
Date:   12/6/2026

Business Questions:
  1. Which industry made the bank the most profit, and was that consistent across all four Florida regions?
  2. Is there a seasonal pattern in loan applications? Which months are busiest, and by how much above the monthly average?
  3. Do riskier borrowers (lower credit scores) pay enough extra interest to cover their higher default rate?
  4. What share of total money lent comes from loans above the 90th percentile, and are those big loans riskier than the rest?

AI Disclosure: I used Claude to understand concepts that I did not fully understand like percentiles (quantiles) and which chart type fits what type of data. Claude also helped me brainstorm and pace the important points to cover in my video. 
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --- 1. LOAD -------------------------------------------------

DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print("Duplicate rows:", df.duplicated().sum())

# DATA QUALITY ISSUES I OBSERVED (before cleaning):
#1 Column names have spaces and capitals (e.g., "Loan Amount")
#2 Blank cells: Application Date (30), Region (128), Credit Score (91).
#3 Application Date is text, not a date. Some are typed differently ("03/14/2025", "March 29 2025") and some are junk ("TBD", "unknown", "00/00/0000")
#4 Loan Amount and Profit are stored as text with "$" and commas so describe() skips them.
#5 Profit has negative values ("-$84,596.43"). Per the dataset card, a negative profit means the bank lost money on a default.
#6 Industry has typos: wrong capitals, extra spaces, and two misspellings ("Resturants", "Constrction")
#7 40 exact duplicate rows
#8 Impossible values: describe() shows Employees max = 9999.This looks like a placeholder, not a real business. Employees min = 0 also needs checking.


# --- 2. CLEAN ------------------------------------------------

# Standardize column names
# Reason: lowercase names with underscores are easier to type (e.g., "Loan Amount" -> "loan_amount")
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: the same loan counted twice would double its profit or loss
df = df.drop_duplicates()

# Parse application_date - coerce junk dates to NaT
# Reason:format="mixed" reads dates typed another way ("03/14/2025", "March 29 2025"); junk like "TBD" becomes NaT (blank)
df["application_date"] = pd.to_datetime(df["application_date"],
                                        format="mixed", errors="coerce")

# Fix loan_amount and profit: strip "$" and ",", convert to float
# Reason: they are stored as text, so Python can't add or average them
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Keep negative profit values
# Reason: per the dataset card, a negative profit is money the bank lost on a default - removing them would hide the losses
print("Loans with negative profit:", (df["profit"] < 0).sum())

# Remove impossible values that describe() reveals
# Reason: 9999 employees is a placeholder someone typed, not a real small business. 0 employees is kept - an owner-only business is real
df = df[df["employees"] != 9999]

# Fill missing region with "Unknown"
# Reason: the loan still counts toward profit totals; we just don't know where it is. Dropping it would undercount the bank's results
df["region"] = df["region"].fillna("Unknown")

# Leave missing credit_score blank (do NOT fill with the median)
# Reason: guessing a score would put the loan in the wrong risk group for Question 3. These loans are only left out of that question
print("Loans missing credit score:", df["credit_score"].isnull().sum())

# Fix industry typos: case and spaces first, then the misspellings
# that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print(df["industry"].value_counts())

print("Bad or missing dates:", df["application_date"].isnull().sum())
print("Clean shape:", df.shape)


# --- 3. DERIVED COLUMNS --------------------------------------

# New columns the business questions need
df["month"] = df["application_date"].dt.month       # for Question 2
df["quarter"] = df["application_date"].dt.quarter
df["defaulted"] = df["loan_status"] == "Default"    # True/False for default rates

# Group credit scores into bands (for Question 3)
# right=False means 600 goes in "600-649", not "Under 600"
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[500, 600, 650, 700, 750, 850],
    right=False,
    labels=["Under 600", "600-649", "650-699", "700-749", "750+"]
)


# --- 4. DESCRIPTIVE SUMMARY ----------------------------------

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))
print("\nLoans by status:")
print(df["loan_status"].value_counts())
print("\nLoans by credit band:")
print(df["credit_band"].value_counts().sort_index())


# --- 5. BUSINESS QUESTION 1 ----------------------------------

# Question 1: Which industry made the bank the most profit, and was that consistent across all four Florida regions?

# Total profit by industry, smallest to largest
industry_profit = df.groupby("industry")["profit"].sum().sort_values()
print("\nQ1 - Total profit by industry:")
print(industry_profit.round(2))

# Check the top industry in each region, one region at a time
for region in ["Central Florida", "North Florida", "South Florida", "Tampa Bay"]:
    region_data = df[df["region"] == region]
    region_profit = region_data.groupby("industry")["profit"].sum().sort_values(ascending=False)
    print("\nTop industry in", region)
    print(region_profit.head(1).round(2))

# Chart: horizontal bar chart of total profit (in thousands of dollars)
plt.figure(figsize=(9, 6))
plt.barh(industry_profit.index, industry_profit.values / 1000, color="steelblue")
plt.axvline(0, color="black", linewidth=1)   # line at $0 to show profit v/s loss
plt.title("Total Bank Profit by Industry (2025 Loans)")
plt.xlabel("Total Profit ($ thousands)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q1_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Technology earned the most profit overall ($1.97M) and led in 3 of 4 regions, but in Central Florida Professional Services led ($670K). Restaurants lost money in every region (-$4.61M total).


# --- 6. BUSINESS QUESTION 2 ----------------------------------

# Question 2: Is there a seasonal pattern in loan applications? Which months are busiest, and by how much above the monthly average?
# Note: the 50 loans with bad or missing dates are left out here, since I can't tell which month they belong to

# Count loan applications in each month
monthly_apps = df.groupby("month")["loan_id"].count()
print("\nQ2 - Loan applications by month:")
print(monthly_apps)

# Average applications per month
monthly_avg = monthly_apps.mean()
print("\nQ2 - Average applications per month:", round(monthly_avg, 1))

# How far above or below the average each month is (in percent)
pct_above = (monthly_apps - monthly_avg) / monthly_avg * 100
print("\nQ2 - Percent above or below the monthly average:")
print(pct_above.round(1).sort_values(ascending=False))

# Chart: bar chart of applications per month with the average as a line
plt.figure(figsize=(10, 6))
plt.bar(monthly_apps.index, monthly_apps.values, color="steelblue")
plt.axhline(monthly_avg, color="black", linestyle="--", label="Monthly average")
plt.title("Loan Applications by Month (2025)")
plt.xlabel("Month (1 = January, 12 = December)")
plt.ylabel("Number of Loan Applications")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q2_applications_by_month.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: March was the busiest month with 603 applications, 47.5% above the monthly average of 409. September was second (510, 24.7% above). December was the slowest (294, 28.1% below average)


# --- 7. BUSINESS QUESTION 3 ----------------------------------

# Question 3: Do riskier borrowers (lower credit scores) pay enough extra interest to cover their higher default rate?
# Note: the 91 loans with no credit score are left out here, since we can't place them in a credit band

# Default rate in each credit band (percent of loans that defaulted)
default_rate = df.groupby("credit_band")["defaulted"].mean() * 100
print("\nQ3 - Default rate by credit band (%):")
print(default_rate.round(1))

# Average interest rate the bank charged each credit band
avg_rate = df.groupby("credit_band")["interest_rate"].mean()
print("\nQ3 - Average interest rate by credit band (%):")
print(avg_rate.round(2))

# Total profit in each credit band - this shows if the extra interest was enough to cover the losses from defaults
band_profit = df.groupby("credit_band")["profit"].sum()
print("\nQ3 - Total profit by credit band:")
print(band_profit.round(2))

# Chart: bar chart of total profit by credit band (in thousands of dollars)
plt.figure(figsize=(9, 6))
plt.bar(band_profit.index, band_profit.values / 1000, color="steelblue")
plt.axhline(0, color="black", linewidth=1)   # line at $0 to show profit v/s loss
plt.title("Total Bank Profit by Borrower Credit Score (2025 Loans)")
plt.xlabel("Credit Score Band")
plt.ylabel("Total Profit ($ thousands)")
plt.tight_layout()
plt.savefig("charts/q3_profit_by_credit_band.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: No. of Borrowers under 600 paid about twice the interest of 750+ borrowers (14.4% v/s 7.2%) but defaulted 8 times as often (27.3% vs 3.3%). Every band below 700 lost money (-$4.81M total), while borrowers 700 and above earned the bank $3.58M.


# --- 8. BUSINESS QUESTION 4 ----------------------------------

# Question 4: What share of total money lent comes from loans above the 90th percentile, and are those big loans riskier than the rest?

# Find the 90th percentile loan amount (90% of loans are smaller)
p90 = df["loan_amount"].quantile(0.90)
print("\nQ4 - 90th percentile loan amount:", p90)

# Split loans into the top tier and everyone else
top_loans = df[df["loan_amount"] > p90]
other_loans = df[df["loan_amount"] <= p90]
print("Number of top-tier loans:", len(top_loans))

# Share of all money lent that went to top-tier loans
top_share = top_loans["loan_amount"].sum() / df["loan_amount"].sum() * 100
print("\nQ4 - Share of total money lent from top-tier loans (%):", round(top_share, 1))

# Default rate for each group
top_default = top_loans["defaulted"].mean() * 100
other_default = other_loans["defaulted"].mean() * 100
print("\nQ4 - Default rate, top-tier loans (%):", round(top_default, 1))
print("Q4 - Default rate, all other loans (%):", round(other_default, 1))

# Chart: bar chart comparing the default rate of the two groups
groups = ["Top 10% (over $210K)", "Other 90%"]
rates = [top_default, other_default]
plt.figure(figsize=(7, 6))
plt.bar(groups, rates, color="steelblue")
plt.title("Default Rate: Largest Loans vs. All Other Loans (2025)")
plt.xlabel("Loan Size Group")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("charts/q4_default_rate_by_loan_size.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Loans above $210,000 (the top 10%) made up 30.0% of all money lent, but they were not riskier: their default rate was 10.2% v/s 10.4% for all other loans.

# --- 9. SAVE CLEAN DATA --------------------------------------

df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")