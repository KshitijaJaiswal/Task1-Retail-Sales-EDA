# Exploratory Data Analysis: Retail Sales

**Author:** Kshitija Jaiswal  |  Data Analytics Internship

EDA of 1,000 retail transactions (2023) covering time trends, customer demographics, products, correlations, and **statistical tests to separate real patterns from noise**.

## Key findings
- **Premium price points (300-500) = 40% of transactions but 88% of revenue.** Price per unit correlates 0.85 with sale value; age correlates -0.06.
- **Age and gender patterns are not statistically real** (all p > 0.4). Only price tier differs significantly (p < 0.001).
- Monthly revenue swings from 23,620 (Sep) to 53,150 (May). Q3 is 24% below Q4.

## Recommendations
1. Grow the premium tier: moving 10% of budget sales up to the 300 tier ≈ +9% revenue.
2. Don't segment marketing by age/gender; invest in loyalty IDs and product SKUs instead.
3. Test an Aug-Sep promotion against the Q3 dip.
4. Plan stock and staffing for ±40% monthly swings.

## Files
- `Retail_Sales_EDA.ipynb`: the analysis
- `retail_sales_dataset.csv`: data (Kaggle: "Retail Sales Dataset")

## Run
`pip install pandas numpy matplotlib seaborn scipy`, then run all cells.

**Tech stack:** Python, pandas, matplotlib, seaborn, SciPy, Jupyter
