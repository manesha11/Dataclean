import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
model=LinearRegression()
data=pd.DataFrame({"Hours_studied":[1,2,3,4,5,6,7,8,9,10],
       "Marks":[35,40,50,55,65,70,75,85,90,95]})
print(data)
x=data[["Hours_studied"]]
y=data[["Marks"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model.fit(x_train,y_train)
newdata=pd.DataFrame({"Hours_studied":[7]})
pred=model.predict(newdata)
print(pred)
