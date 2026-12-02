expenses = []
total = 0

for i in range(3):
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

    expenses.append({
        "name": expense,
        "amount": amount,
        "category": category
    })

    total = total + amount

print("\n----- EXPENSE REPORT -----")

for item in expenses:
    print(item["name"], item["amount"], item["category"])

print("Total Expense: Rs.", total)