import pandas as pd

data = pd.read_csv("expenses.csv")

expense = input("Enter expense name: ").lower()
amount = float(input("Enter amount: "))

if expense in ["lunch", "breakfast", "dinner"]:
    category = "Food"
elif expense in ["bus", "train", "petrol"]:
    category = "Travel"
elif expense in ["shirt", "shoes", "bag"]:
    category = "Shopping"
elif expense in ["electricity", "water", "rent"]:
    category = "Bills"
else:
    category = "Other"

new_expense = pd.DataFrame([{
    "expense": expense,
    "amount": amount,
    "category": category
}])

data = pd.concat([data, new_expense], ignore_index=True)

data.to_csv("expenses.csv", index=False)

print("Expense saved successfully!")
print("Category:", category)
