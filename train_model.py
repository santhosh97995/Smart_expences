import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pickle

data = {
    "expense": [
        "petrol", "diesel", "bus ticket", "train ticket",
        "auto fare", "cab fare", "bike service",
        "flight ticket", "travel", "fuel", "parking fee",

        "lunch", "dinner", "breakfast", "pizza",
        "burger", "tea", "coffee", "restaurant food",
        "milk", "vegetables", "fruits", "groceries",

        "clothes", "shoes", "shopping", "dress",
        "shirt", "jeans", "bag", "watch",

        "electricity bill", "water bill", "mobile recharge",
        "internet bill", "gas bill", "wifi bill",
        "telephone bill",

        "medicine", "doctor fee", "hospital bill",
        "tablet", "medical checkup", "pharmacy",
        "blood test",

        "movie ticket", "game", "amusement park",
        "concert", "entertainment", "ott subscription"
    ],

    "category": [
        "Travel", "Travel", "Travel", "Travel",
        "Travel", "Travel", "Travel", "Travel",
        "Travel", "Travel", "Travel",

        "Food", "Food", "Food", "Food",
        "Food", "Food", "Food", "Food",
        "Food", "Food", "Food", "Food",

        "Shopping", "Shopping", "Shopping", "Shopping",
        "Shopping", "Shopping", "Shopping", "Shopping",

        "Bills", "Bills", "Bills", "Bills",
        "Bills", "Bills", "Bills",

        "Medical", "Medical", "Medical",
        "Medical", "Medical", "Medical",
        "Medical",

        "Entertainment", "Entertainment", "Entertainment",
        "Entertainment", "Entertainment", "Entertainment"
    ]
}

df = pd.DataFrame(data)

model = Pipeline([
    ("vectorizer", CountVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB())
])

model.fit(df["expense"], df["category"])

with open("expense_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Improved ML Model Successfully Trained!")