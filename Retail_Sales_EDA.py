#!/usr/bin/env python
# coding: utf-8

# # Exploratory Data Analysis: Retail Sales
# ### What really drives revenue, and what only looks like it does
# 
# **Author:** Kshitija Jaiswal  |  **Track:** Data Analytics, Level 1 · Task 1  |  **Tools:** Python, pandas, matplotlib, seaborn, SciPy

# ## Executive summary
# 
# **Data:** 1,000 retail transactions across 2023 (Beauty, Clothing, Electronics), with customer age and gender. Total revenue: **456,000**.
# 
# **Key findings**
# 1. **Price point drives revenue; customer profile doesn't.** The two premium price points (300 and 500 per unit) are only **40% of transactions but 88% of revenue**. Price per unit correlates **0.85** with transaction value. Age correlates **-0.06**.
# 2. **The demographic patterns are not reliable.** Under-25s seem to spend more per visit and over-55s seem to prefer Electronics, but statistical tests show these gaps **could easily be chance** (all p > 0.4). Marketing built on them would be built on noise.
# 3. **Revenue swings a lot month to month.** The peak (May, 53,150) is **2.3×** the low (September, 23,620). Q3 is the weakest quarter, **24% below Q4**.
# 4. **The three categories are almost equal** (31-34% of revenue each). There's no "star" category; the money is in *price tiers within* each category.
# 
# **Recommendations** (details in the Conclusion)
# - **Grow the premium tier:** moving just 10% of budget purchases up to the 300 tier would add about **9% to revenue**.
# - **Don't split marketing by age or gender.** Use one message focused on value, and invest in capturing repeat-customer and product data instead.
# - **Test a promotion for the Q3/September dip**, measured against 2023's numbers.

# ## About the dataset
# 
# **Source:** *Retail Sales Dataset* (Kaggle, search "retail sales dataset"). This is a commonly used training dataset that simulates a year of store transactions.
# 
# | Column | Meaning |
# |---|---|
# | `Transaction ID` | Unique ID of the sale |
# | `Date` | Date of purchase |
# | `Customer ID` | Customer identifier |
# | `Gender`, `Age` | Customer demographics |
# | `Product Category` | Beauty, Clothing or Electronics |
# | `Quantity` | Units bought (1-4) |
# | `Price per Unit` | Price of one unit (the currency isn't specified) |
# | `Total Amount` | Quantity × Price per Unit |

# ## 1. Setup

# In[1]:


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "grid.color": "#e6e6e6"})
pd.set_option("display.float_format", "{:,.2f}".format)

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
CAT_COLORS = {"Beauty": BLUE, "Clothing": ORANGE, "Electronics": AQUA}     # fixed colour per category
GENDER_COLORS = {"Female": BLUE, "Male": ORANGE}


# ## 2. Load the data and first inspection

# In[2]:


df = pd.read_csv("retail_sales_dataset.csv")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
df.head()


# In[3]:


pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "nulls": df.isna().sum(),
    "unique values": df.nunique(),
    "example": df.iloc[0],
})


# In[4]:


print(f"Duplicate rows                    : {df.duplicated().sum()}")
print(f"Duplicate Transaction IDs         : {df['Transaction ID'].duplicated().sum()}")
print(f"Customers who appear more than once: {df['Customer ID'].duplicated().sum()}")
print(f"Total = Quantity x Price on every row: {(df['Total Amount'] == df['Quantity'] * df['Price per Unit']).all()}")
print(f"Date range                        : {df['Date'].min()} to {df['Date'].max()}")


# **Observations**
# - **The data is clean:** no missing values, no duplicates, and `Total Amount` equals `Quantity × Price per Unit` on every row. No cleaning is needed, only preparation: dates are parsed, and age groups, month, quarter and weekday columns are added.
# - **Every customer appears exactly once**, so there is no repeat-purchase history. Questions like loyalty or customer lifetime value can't be answered from this data. That shapes Recommendation 2.
# - **There are no product names.** Each category sells at exactly 5 price points, so **category + price** serves as the "product line" (15 in total) for the product analysis.
# - 2 transactions are dated 1 Jan 2024. They're kept for totals but left out of monthly trends, since one day can't stand for a whole month.

# In[5]:


# Light preparation for analysis
df["Date"] = pd.to_datetime(df["Date"])
df["Customer ID"] = df["Customer ID"].astype("string")

df["Month"] = df["Date"].dt.to_period("M")
df["Quarter"] = df["Date"].dt.to_period("Q")
df["Weekday"] = df["Date"].dt.day_name()

age_bins = [17, 25, 35, 45, 55, 64]
age_labels = ["18-25", "26-35", "36-45", "46-55", "56-64"]
df["Age Group"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels)

# No product names in this dataset: each category sells at 5 fixed prices, so
# category + price identifies a product line (e.g. "Electronics @ 500")
df["Product Line"] = df["Product Category"] + " @ " + df["Price per Unit"].astype(str)
df["Price Tier"] = np.where(df["Price per Unit"] >= 300, "Premium (300-500)", "Budget (25-50)")

# 2 transactions fall on 1 Jan 2024 - a single day can't represent a month, so trends use 2023 only
y2023 = df[df["Date"].dt.year == 2023]
print(f"Transactions used for time trends: {len(y2023)} (excluded {len(df) - len(y2023)} from 1 Jan 2024)")
print(f"Product lines: {df['Product Line'].nunique()}")


# ## 3. Descriptive statistics

# In[6]:


num_cols = ["Age", "Quantity", "Price per Unit", "Total Amount"]   # Transaction ID is a label, not a measure

desc = pd.DataFrame({
    "mean":   df[num_cols].mean(),
    "median": df[num_cols].median(),
    "mode":   [", ".join(map(str, df[c].mode().tolist())) for c in num_cols],   # can have several modes
    "std":    df[num_cols].std(),
    "min":    df[num_cols].min(),
    "max":    df[num_cols].max(),
    "skew":   df[num_cols].skew(),
})
desc


# In[7]:


fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
sns.histplot(df["Age"], bins=24, ax=axes[0], color=BLUE, edgecolor="white")
axes[0].set_title("Age")
for ax, c in zip(axes[1:], ["Quantity", "Price per Unit"]):
    vc = df[c].value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc.values, color=BLUE, edgecolor="white", width=0.6)
    ax.set_title(c); ax.grid(axis="x", visible=False)
sns.histplot(df["Total Amount"], bins=30, ax=axes[3], color=BLUE, edgecolor="white")
axes[3].axvline(df["Total Amount"].mean(), color=ORANGE, linewidth=2, label=f"mean {df['Total Amount'].mean():.0f}")
axes[3].axvline(df["Total Amount"].median(), color="#333", linewidth=2, linestyle="--", label=f"median {df['Total Amount'].median():.0f}")
axes[3].set_title("Total Amount"); axes[3].legend(frameon=False, fontsize=8)
for ax in axes: ax.set_ylabel("Transactions"); ax.set_xlabel("")
plt.tight_layout(); plt.show()


# **Observations**
# - **Age** is spread almost evenly from 18 to 64 (mean 41.4, median 42, skew ≈ 0). There's no dominant age band, and it has two modes (43 and 64), which is typical of a flat distribution.
# - **Quantity** is also flat: 1, 2, 3 and 4 units each occur about 25% of the time.
# - **Price per Unit has only 5 values** (25, 30, 50, 300, 500) with a gap between "budget" and "premium". Its mean (180) describes no real product, which shows why the mean can mislead on non-continuous data.
# - **Total Amount is strongly right-skewed** (skew 1.38). The **mean (456) is 3.4× the median (135)**. The typical sale is small, and a minority of large sales lift the average. Reporting "average sale = 456" would overstate what a normal customer spends.

# ## 4. Time series: how do sales move through the year?

# In[8]:


monthly = y2023.groupby("Month").agg(Revenue=("Total Amount", "sum"), Transactions=("Transaction ID", "count"))
monthly.index = monthly.index.to_timestamp()
avg = monthly["Revenue"].mean()

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax = axes[0]
ax.plot(monthly.index, monthly["Revenue"], color=BLUE, linewidth=2, marker="o", markersize=6)
ax.axhline(avg, color=GREY, linestyle="--", linewidth=1)
ax.text(monthly.index[0], avg * 1.02, f"monthly average {avg:,.0f}", fontsize=9, color="#555")
for label, idx in [("Peak", monthly["Revenue"].idxmax()), ("Low", monthly["Revenue"].idxmin())]:
    v = monthly.loc[idx, "Revenue"]
    ax.annotate(f"{label}: {idx:%b} {v:,.0f}", (idx, v), xytext=(10, 8 if label == "Peak" else -16),
                textcoords="offset points", fontsize=9, fontweight="bold")
ax.set_title("Monthly revenue, 2023"); ax.set_ylabel("Revenue")
ax.set_ylim(monthly["Revenue"].min() * 0.85, monthly["Revenue"].max() * 1.1)
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))

axes[1].plot(monthly.index, monthly["Transactions"], color=ORANGE, linewidth=2, marker="o", markersize=5)
axes[1].set_title("Monthly number of transactions"); axes[1].set_ylabel("Transactions")
axes[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
plt.tight_layout(); plt.show()

monthly.assign(**{"Avg transaction": monthly["Revenue"] / monthly["Transactions"]}).T


# **Observations**
# - Revenue averages **37,872 a month** but is very uneven: **May peaks at 53,150** and **September drops to 23,620**, less than half of May.
# - Revenue mostly follows the **number of transactions** (May had the most, 105; September the fewest, 65).
# - **Transaction count isn't the whole story, though.** August had 94 transactions but only average revenue, because its average sale was just 393, compared with 518 in February. Revenue depends on *what* is bought, not only *how many* people buy, and this points to the price-tier finding in Section 8.

# In[9]:


quarterly = y2023.groupby("Quarter").agg(Revenue=("Total Amount", "sum"), Transactions=("Transaction ID", "count"))
quarterly["Share of year"] = quarterly["Revenue"] / quarterly["Revenue"].sum() * 100
labels = [str(q).replace("2023", "") for q in quarterly.index]

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(labels, quarterly["Revenue"], color=BLUE, linewidth=2, marker="o", markersize=8)
for x, v, s in zip(labels, quarterly["Revenue"], quarterly["Share of year"]):
    ax.annotate(f"{v:,.0f}\n({s:.0f}%)", (x, v), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
ax.set_ylim(quarterly["Revenue"].min() * 0.85, quarterly["Revenue"].max() * 1.12)
ax.set_title("Quarterly revenue, 2023"); ax.set_ylabel("Revenue")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
plt.tight_layout(); plt.show()
quarterly


# **Observations**
# - **Q4 (28%) and Q2 (27%) are the strongest quarters.** **Q3 is the weakest at 21%**, about 24% below Q4. The dip is driven by September.
# - Q1 starts slowly (24%) despite a strong February.
# - **Caution:** this is a single year. A month-to-month test on transaction counts is borderline (p ≈ 0.08), so the Q3 dip is a pattern worth testing, not a proven seasonal law. Two or three years of data would confirm whether it repeats.

# ## 5. Customer demographics

# In[10]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Age groups split by gender
ag = df.groupby(["Age Group", "Gender"], observed=True).size().unstack()
x = np.arange(len(ag))
for i, g in enumerate(["Female", "Male"]):
    axes[0].bar(x + (i - 0.5) * 0.38, ag[g], width=0.38, color=GENDER_COLORS[g], label=g, edgecolor="white", linewidth=1.5)
axes[0].set_xticks(x); axes[0].set_xticklabels(ag.index)
axes[0].set_title("Customers by age group and gender"); axes[0].set_ylabel("Customers")
axes[0].legend(frameon=False, ncol=2, loc="upper left"); axes[0].grid(axis="x", visible=False)
axes[0].set_ylim(0, ag.values.max() * 1.25)

# Gender: customers vs revenue share
g = df.groupby("Gender").agg(Customers=("Customer ID", "count"), Revenue=("Total Amount", "sum"))
share = (g / g.sum() * 100)
for i, metric in enumerate(["Customers", "Revenue"]):
    left = 0
    for gender in ["Female", "Male"]:
        v = share.loc[gender, metric]
        axes[1].barh(i, v, left=left, color=GENDER_COLORS[gender], edgecolor="white", linewidth=2,
                     label=gender if i == 0 else None)
        axes[1].text(left + v / 2, i, f"{gender}\n{v:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += v
axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["Share of\ncustomers", "Share of\nrevenue"])
axes[1].set_xlim(0, 100); axes[1].xaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].set_title("Gender breakdown"); axes[1].grid(visible=False)

# Average spend per transaction by age group, with 95% confidence interval
sns.barplot(data=df, x="Age Group", y="Total Amount", ax=axes[2], color=BLUE, errorbar=("ci", 95),
            err_kws={"color": "#333", "linewidth": 1.5}, capsize=0.15, width=0.6)
axes[2].set_title("Average spend per transaction (95% CI)"); axes[2].set_ylabel("Avg Total Amount"); axes[2].set_xlabel("")
axes[2].grid(axis="x", visible=False)
plt.tight_layout(); plt.show()

df.groupby("Age Group", observed=True).agg(Customers=("Customer ID", "count"), Revenue=("Total Amount", "sum"),
                                           Avg_spend=("Total Amount", "mean"), Avg_items=("Quantity", "mean"))


# **Observations**
# - **Age groups are fairly balanced.** 46-55 is the largest (229 customers) and 18-25 the smallest (169). Inside each group, women and men are close to 50/50.
# - **Gender is almost perfectly balanced**: 51.0% of customers are female and 51.1% of revenue comes from women. Average spend per sale is practically identical (457 vs 455).
# - **Spend per sale seems to fall with age**, from 500 (18-25) to 412 (56-64). But the **95% confidence intervals overlap heavily** (the black error bars), so this trend may not be real. It's formally tested in Section 8.

# ## 6. Product analysis

# In[11]:


cat = df.groupby("Product Category").agg(Revenue=("Total Amount", "sum"), Units=("Quantity", "sum"),
                                         Transactions=("Transaction ID", "count"))
cat["Avg transaction"] = cat["Revenue"] / cat["Transactions"]
cat["Revenue share %"] = cat["Revenue"] / cat["Revenue"].sum() * 100
cat = cat.sort_values("Revenue", ascending=False)

fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.bar(cat.index, cat["Revenue"], color=[CAT_COLORS[c] for c in cat.index], width=0.55, edgecolor="white", linewidth=2)
for b, v, s in zip(bars, cat["Revenue"], cat["Revenue share %"]):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}\n({s:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, cat["Revenue"].max() * 1.2)
ax.set_title("Revenue by product category"); ax.set_ylabel("Revenue")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}")); ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.show()
cat


# In[12]:


lines = (df.groupby(["Product Line", "Product Category", "Price per Unit"])
           .agg(Units=("Quantity", "sum"), Revenue=("Total Amount", "sum"))
           .reset_index().sort_values("Units", ascending=False))
top10 = lines.head(10).iloc[::-1]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].barh(top10["Product Line"], top10["Units"], color=[CAT_COLORS[c] for c in top10["Product Category"]], edgecolor="white", linewidth=1.5)
for y, v in enumerate(top10["Units"]):
    axes[0].text(v + 2, y, str(v), va="center", fontsize=9)
axes[0].set_title("Top 10 best-selling product lines (units sold)"); axes[0].set_xlabel("Units sold")
axes[0].set_xlim(0, top10["Units"].max() * 1.12); axes[0].grid(axis="y", visible=False)

by_rev = lines.sort_values("Revenue").tail(10)
axes[1].barh(by_rev["Product Line"], by_rev["Revenue"], color=[CAT_COLORS[c] for c in by_rev["Product Category"]], edgecolor="white", linewidth=1.5)
axes[1].set_title("Top 10 product lines by revenue"); axes[1].set_xlabel("Revenue")
axes[1].xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}")); axes[1].grid(axis="y", visible=False)

handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CAT_COLORS.values()]
fig.legend(handles, CAT_COLORS.keys(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(); plt.show()


# **Observations**
# - **The categories are almost tied on revenue:** Electronics 34.4%, Clothing 34.1%, Beauty 31.5%. Clothing has the most transactions (351) and units (894). Beauty has the fewest sales but the highest average sale (467).
# - **Best-selling ≠ best-earning.** By units, Clothing dominates (4 of the top 7 lines). By revenue, the **500-price lines** lead (Electronics @ 500 and Beauty @ 500 at about 84,500 each), even though they sell fewer units.
# - Units sold vary only from 133 to 193 across all 15 lines, while revenue per line varies **more than 20×**. **The price point, not popularity, decides which products matter for revenue.**

# In[13]:


# Which categories does each age group spend on? (share of that group's revenue)
mix = pd.crosstab(df["Age Group"], df["Product Category"], values=df["Total Amount"], aggfunc="sum", normalize="index") * 100

fig, ax = plt.subplots(figsize=(6.5, 3.8))
sns.heatmap(mix, annot=True, fmt=".0f", cmap="Blues", vmin=15, vmax=45, linewidths=2, linecolor="white",
            cbar_kws={"label": "% of age group's revenue", "format": "%.0f%%"}, ax=ax)
for t in ax.texts: t.set_text(t.get_text() + "%")
ax.set_title("Category mix by age group"); ax.set_xlabel(""); ax.set_ylabel("")
plt.tight_layout(); plt.show()


# **Observations**
# - At first glance there are clear preferences: **56-64 year olds put 42% of their spend into Electronics and only 22% into Beauty**, **26-35 year olds favour Clothing (41%)**, and **18-25 lean towards Beauty (37%)**.
# - These patterns are tempting to act on, such as "target Beauty ads at young customers". Section 8 tests whether they're real before any recommendation relies on them.

# ## 7. Correlation between numerical variables

# In[14]:


corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(6, 4.6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
            linewidths=2, linecolor="white", cbar_kws={"label": "Pearson r"}, ax=ax)
ax.set_title("Correlation matrix")
plt.tight_layout(); plt.show()


# **Observations**
# - **Total Amount vs Price per Unit: r = 0.85**, a very strong link. The price of the item explains most of what a sale is worth.
# - **Total Amount vs Quantity: r = 0.37**, a moderate link. Buying more units helps, but much less than buying pricier items.
# - **Quantity vs Price per Unit: r = 0.02.** Customers don't buy fewer units of expensive items, so premium products don't shrink basket size.
# - **Age correlates with nothing** (all |r| < 0.07). Knowing a customer's age tells you almost nothing about how much they'll spend.

# ## 8. The non-obvious insight: price tier, not the customer, drives revenue
# 
# The correlation matrix suggested that price matters far more than who the customer is. The two analyses below make that concrete:
# 1. **How much revenue does each price point really carry?**
# 2. **Are the age and gender differences from earlier real, or just chance?**

# In[15]:


tier = df.groupby("Price per Unit").agg(Transactions=("Transaction ID", "count"), Revenue=("Total Amount", "sum"))
tier_share = tier / tier.sum() * 100

shades = {25: "#cfe2f9", 30: "#9ec4f2", 50: "#5d9be8", 300: "#257de0", 500: "#0d4f9e"}   # one hue, light -> dark = cheap -> expensive
fig, ax = plt.subplots(figsize=(10, 3.4))
for i, metric in enumerate(["Transactions", "Revenue"]):
    left = 0
    for price in tier_share.index:
        v = tier_share.loc[price, metric]
        ax.barh(i, v, left=left, color=shades[price], edgecolor="white", linewidth=2)
        if v > 4:
            ax.text(left + v / 2, i, f"{price}\n{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if price >= 50 else "#1a1a1a", fontweight="bold")
        left += v
ax.set_yticks([0, 1]); ax.set_yticklabels(["Share of\ntransactions", "Share of\nrevenue"])
ax.set_xlim(0, 100); ax.xaxis.set_major_formatter(mtick.PercentFormatter()); ax.grid(visible=False)
prem = tier_share.loc[[300, 500]].sum()
ax.set_title(f"Price per unit: the two premium price points are {prem['Transactions']:.0f}% of transactions "
             f"but {prem['Revenue']:.0f}% of revenue")
plt.tight_layout(); plt.show()
tier_share.round(1)


# **Observations**
# - Each price point gets about **the same number of transactions (18-21%)**, but the revenue split is completely different:
#   - **Budget prices (25, 30, 50): 60% of transactions → only 12% of revenue**
#   - **Premium prices (300, 500): 40% of transactions → 88% of revenue**
# - This isn't visible in the category charts, because every category sells at every price point. The real split in this business is **across price tiers, not categories**.
# - **What it means:** moving even a small share of customers from budget to premium items has a large effect. Converting 10% of budget transactions (≈ 60 sales) into 300-tier sales would add about **42,000 (≈ 9%) to annual revenue**.

# In[16]:


# Are the demographic differences seen above REAL, or just noise in 1,000 rows?
tests = []
chi2, p, *_ = stats.chi2_contingency(pd.crosstab(df["Age Group"], df["Product Category"]))
tests.append(("Category choice differs by age group?", "Chi-square", p))
chi2, p, *_ = stats.chi2_contingency(pd.crosstab(df["Gender"], df["Product Category"]))
tests.append(("Category choice differs by gender?", "Chi-square", p))
h, p = stats.kruskal(*[g["Total Amount"] for _, g in df.groupby("Age Group", observed=True)])
tests.append(("Spend per transaction differs by age group?", "Kruskal-Wallis", p))
u, p = stats.mannwhitneyu(*[g["Total Amount"] for _, g in df.groupby("Gender")])
tests.append(("Spend per transaction differs by gender?", "Mann-Whitney U", p))
h, p = stats.kruskal(*[g["Total Amount"] for _, g in df.groupby("Weekday")])
tests.append(("Spend per transaction differs by weekday?", "Kruskal-Wallis", p))
h, p = stats.kruskal(*[g["Total Amount"] for _, g in df.groupby("Price Tier")])
tests.append(("Spend per transaction differs by price tier?", "Kruskal-Wallis", p))

t = pd.DataFrame(tests, columns=["Question", "Test", "p-value"])
t["Verdict (alpha = 0.05)"] = np.where(t["p-value"] < 0.05, "REAL difference", "Could be chance")
t["p-value"] = t["p-value"].map(lambda p: f"{p:.3f}" if p >= 0.001 else "< 0.001")
t


# **Observations**
# - **Only one difference is statistically real: price tier** (p < 0.001).
# - **Every demographic pattern could be chance** (p = 0.43 to 0.94): the age-group category preferences, the falling spend with age, gender differences and the weekday effect. With 1,000 transactions split into many small groups, gaps of this size appear by chance all the time.
# - **Why this matters:** an EDA that stopped at the charts might recommend "target Electronics at over-55s" or "push Beauty to under-25s". Those campaigns would rest on patterns that probably don't exist. **Testing before recommending** keeps the business from spending money on noise.

# ## Conclusion
# 
# | Question | Answer |
# |---|---|
# | How healthy is the data? | Clean and consistent (no nulls or duplicates), but there are **no repeat customers and no product names** |
# | When do sales happen? | Very uneven months: **May peak (53,150)**, **September low (23,620)**. Q3 is the weakest quarter |
# | Who are the customers? | Balanced: ages spread evenly from 18-64, about 51% female. **Demographics don't predict spend** |
# | What sells? | Three categories, almost equal on revenue. **Premium price points: 40% of sales → 88% of revenue** |
# | What drives the value of a sale? | **Price per unit (r = 0.85)**, then quantity (r = 0.37). Not age, gender or weekday |
# 
# ### Business recommendations
# 
# **1. Grow the premium tier, the biggest lever available.**
# Premium items (300-500) earn 88% of revenue from 40% of sales. Tactics:
# - "Upgrade" suggestions at checkout and online
# - Bundles that pair a budget item with a premium one
# - Premium items placed at eye level in store and first in online listings
# 
# Moving just **10% of budget sales up to the 300 tier ≈ +42,000 (+9%) a year**. *Measure it with:* share of transactions at 300+ and average sale value, tracked monthly.
# 
# **2. Stop segmenting marketing by age or gender, and start collecting better data.**
# The tests show no real difference in what or how much each age group or gender buys. Separate campaigns by demographics would double the cost for no gain, so run **one value-focused campaign**. Put the savings into:
# - a **loyalty / customer-ID programme**, so repeat purchases can be tracked (today every customer appears only once)
# - **product-level SKUs**
# 
# Together these enable real segmentation later, such as the RFM approach used in Task 2.
# 
# **3. Plan around the Q3 dip, and test whether a promotion fixes it.**
# September revenue is less than half of May's. Run a **targeted promotion in August-September** (for example, early festive-season offers on premium lines), then compare with September 2023 (23,620). Because the evidence is one year only, treat this as an **experiment** and keep it only if revenue rises.
# 
# **4. Plan stock and staff for ±40% monthly swings.**
# Monthly revenue ranged from 62% to 140% of the average. Stock premium lines ahead of the strong months (Feb, May, Oct, Dec) instead of spreading stock evenly.
# 
# ### Limitations
# - **One year, 1,000 rows:** small groups make many differences statistically invisible. More data could reveal real effects that this sample can't detect.
# - **No repeat customers, product names, costs or profit:** the analysis covers revenue, not profitability or loyalty.
# - **Simulated training data:** the patterns are useful for practising the method, but a real store would show stronger seasonality and customer differences.
