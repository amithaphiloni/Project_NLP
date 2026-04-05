import pandas as pd

# טעינת נתוני הסרטים
df = pd.read_csv('IMDB Dataset.csv')

# הדפסת 5 השורות הראשונות כדי לעמוד בדרישות המטלה
print(df.head())