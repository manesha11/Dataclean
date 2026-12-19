import pandas as pd
import numpy as np
df=pd.read_csv("pre-owned cars.csv")
# print(df.shape)
# print(df.to_string())
# print(df.isnull().sum())
# print(df.describe(include='all').T)
# print(df)
# print(df.info())
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)
df.columns = df.columns.str.strip()
df.columns = df.columns.str.title()
text_cols = df.select_dtypes(include='str').columns
df[text_cols]=df[text_cols].apply(lambda col: col.str.strip())
df[text_cols] = df[text_cols].apply(lambda col: col.str.title())

st_col=df.select_dtypes(include=['str']).columns
print(df[st_col].isnull().sum())
st_cols=df.select_dtypes(include='str').columns
df[st_cols]=df[st_cols].fillna('Unknown')
# print(df[st_cols])

num_cols=df.select_dtypes(include='number').columns
print(df[num_cols].isnull().sum())
df[num_cols]=df[num_cols].fillna(df[num_cols].median())
# print(df[num_cols])

num_col = df.select_dtypes(include='number').columns
df = df[(df[num_col] > 0).all(axis=1)]
# print(df[num_col])
print(df.to_string(index=False))
# print(df.columns.tolist())
# print(df.dtypes)

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
model=LinearRegression()
x=df[[""]]
y=df[""]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model.fit(x_train,y_train)
pred=model.predict(pd.DataFrame({"":[]}))
print(pred)