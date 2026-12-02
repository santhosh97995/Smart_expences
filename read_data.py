import pandas as pd

# Read expense dataset
data = pd.read_csv("expenses.csv")

# Display all expenses
print("MY EXPENSE DATASET")
print(data)

# Calculate total expense
total = data["amount"].sum()

print("Total Expenses: Rs.", total)
# Category-wise expenses

print("\nCATEGORY-WISE EXPENSES")

category_total = data.groupby("category")["amount"].sum()

print(category_total)
# Expense Summary

highest = data["amount"].max()
lowest = data["amount"].min()
average = data["amount"].mean()

print("\n----- EXPENSE SUMMARY -----")

print("Total:", data["amount"].sum())
print("Highest:", highest)
print("Lowest:", lowest)
print("Average:", round(average, 2))