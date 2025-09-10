import pandas as pd
from sklearn.preprocessing import OneHotEncoder
import seaborn as sns
import matplotlib.pyplot as plt
import joblib #used to store the model
# load data (excel)
data = pd.read_excel("data1.xlsx")

# categorization of data wrt datatypes
obj = (data.dtypes == 'object') 
object1 = list(obj[obj].index) 
print('categorical variables', len(object1)) 

obj1 = (data.dtypes == 'int')
object2 = list(obj1[obj1].index)
print('integer variables', len(object2)) 

obj2 = (data.dtypes == 'float') 
objects3 = list(obj2[obj2].index) 
print("float variables", len(objects3))

#heatmap to find creation between numerical values in the data 
numeric_data=data.select_dtypes(include=['number'])
plt.figure(figsize=(12,6))
sns.heatmap(numeric_data.corr(),cmap='BrBG',fmt='.2f',linewidths=2,annot=True)
plt.show()

# removing columns which are not used in machine learning
newdata = data.drop(['Id'], axis=1)

# one hot encoding for categorical features
s_object = list(newdata.select_dtypes(include=['object']).columns)
oh_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
oh_cols = pd.DataFrame(oh_encoder.fit_transform(newdata[s_object]))

# fix index and column names
oh_cols.index = newdata.index
oh_cols.columns = oh_encoder.get_feature_names_out()

# drop original categorical columns
df_final = newdata.drop(s_object, axis=1)

# concatenate with encoded columns
df_final = pd.concat([df_final, oh_cols], axis=1)

# Handle NaN values before training
# Drop rows where SalePrice (target) is missing
df_final = df_final.dropna(subset=['SalePrice'])

# Separate features and target
x = df_final.drop(['SalePrice'], axis=1)
y = df_final['SalePrice']

# Fill NaN in features with median
x = x.fillna(x.median())

# train test split
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, test_size=0.2, random_state=0
)

# random forest regression
from sklearn.ensemble import RandomForestRegressor
model_rfr = RandomForestRegressor(n_estimators=10)
model_rfr.fit(x_train, y_train)
y_pred1 = model_rfr.predict(x_test)
print("Random Forest - MAPE:", mean_absolute_percentage_error(y_test, y_pred1))

# linear regression
from sklearn.linear_model import LinearRegression
modelLR = LinearRegression()
modelLR.fit(x_train, y_train)
y_pred2 = modelLR.predict(x_test)
print("Linear Regression - MAPE:", mean_absolute_percentage_error(y_test, y_pred2))
# save Random Forest model
joblib.dump(model_rfr, "random_forest_model.pkl")
# save Linear Regression model
joblib.dump(modelLR, "linear_regression_model.pkl")
# Store the MAPE results
mape_rfr = mean_absolute_percentage_error(y_test, y_pred1)
mape_lr = mean_absolute_percentage_error(y_test, y_pred2)

# Print them again
print("Random Forest - MAPE:", mape_rfr)
print("Linear Regression - MAPE:", mape_lr)

# Comparison graph
models = ['Random Forest', 'Linear Regression']
mape_values = [mape_rfr, mape_lr]

plt.figure(figsize=(6, 4))
plt.bar(models, mape_values, color=['green', 'blue'])
plt.ylabel('MAPE (Mean Absolute Percentage Error)')
plt.title('Model Comparison - Lower is Better')
plt.show()
