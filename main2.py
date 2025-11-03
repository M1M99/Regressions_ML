import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import pandas as pd
import seaborn as sns

#1.
df = pd.read_excel("car_sales_1000.xlsx")
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
#doldurmaq uchun
# num_cols = ["ModelYear", "Mileage_km","Seats"]
num_cols = ["ModelYear", "Mileage_km"]
imputer = SimpleImputer(strategy="mean")
df[num_cols] = imputer.fit_transform(df[num_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
df[["FuelType", "Transmission"]] = cat_imputer.fit_transform(df[["FuelType", "Transmission"]])

#2.
for col in df.columns:
    print(col, df[col].dtype)

num_cols = df.select_dtypes(include=["int64","float64"]).columns.drop("Price_AZN")
cat_cols = df.select_dtypes(include=["object"]).columns
# 3.
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

X = df.drop("Price_AZN", axis=1)
y = df["Price_AZN"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# 4.
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
model.fit(X_train, y_train)

pred = model.predict(X_test)

r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)

print(f"R^2: {r2}, MAE: {mae}, MSE: {mse}")

#84% (Yaxsidi)

#5.
encoder = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
encoded_features = encoder.get_feature_names_out(cat_cols)
feature_names = list(num_cols) + list(encoded_features)

importances = pd.Series(model.named_steps["regressor"].coef_, index=feature_names)
print(importances.sort_values(ascending=False).head(10))
#en cox tesir eden
# Brand_Mercedes
# Brand_BMW
# Brand_Audi
# ModelYear
# EngineSize_L
# 6.

# brand = input("Brand (Toyota, BMW, Kia): ")
# year = int(input("Year: "))
# engine = float(input("Engine (L): "))
# fuel = input("(Petrol, Diesel, Hybrid, Electric): ")
# trans = input("Transmission (Automatic, Manual): ")
# mileage = int(input("Milage (km): "))
# seats = int(input("Seat: "))
#
# new_car = pd.DataFrame([[brand, year, engine, fuel, trans, mileage, seats]],
#                        columns=X.columns)
# pred_price = model.predict(new_car)[0]
# print(f"Approximate: {pred_price} AZN")

# 7.
plt.subplot(3,1,1)
df.groupby("Brand")["Price_AZN"].mean().sort_values(ascending=False).plot(kind="bar", color="skyblue")
plt.title("Brand Price AZN")
plt.ylabel("Average Price with (AZN)")
plt.xlabel("Brand")
plt.show()

plt.subplot(3,1,2)
plt.scatter(df["Mileage_km"], df["Price_AZN"], alpha=0.6)
plt.title("Mileage and Price Correlation")
plt.xlabel("Mileage (km)")
plt.ylabel("Price (AZN)")
plt.show()

plt.subplot(3,1,3)
sns.boxplot(x="FuelType", y="Price_AZN",data=df)
plt.show()

corr = df["Mileage_km"].corr(df["Price_AZN"])
print(corr)
#menfi elaqe

# 8.
# 1.	Hansı faktor qiymətə ən çox təsir edir?
print(importances.sort_values(ascending=False).head(5))
# 2.	Mühərrik ölçüsü və yürüş arasında əlaqə varmı?
corr = df['EngineSize_L'].corr(df["Mileage_km"])
print("Elaqe",corr) #-3 muherrik size artikca milage azalmaga meyillidi
# 3.	R² nəticəsi modelin keyfiyyətini necə göstərir?
print("R_Score",r2_score(y_test, pred)) #80%
# 4.
# Brand, FuelType, Transmission , Mileage_km
# olmasa melumat iskisi ola biler r2 duserrek dogru texminler vermez

# 5. 5.	Bu modeli gələcəkdə necə inkişaf etdirmək olar?
# r2 artirmaq olar ve data cox data elave edib dogrulug payini artira bilerik
#elave olaraq reng 100km/avarage full comsumption u elave etmele daha dogru
# neticeler almaq olar