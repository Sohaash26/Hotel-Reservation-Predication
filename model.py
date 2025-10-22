import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle



df = pd.read_csv('first inten project.csv')

df = df.drop('Booking_ID', axis=1, errors='ignore')

#-------------- Mapping and Encoding: ---------------

meal_map = {'Not Selected': 0, 'Meal Plan 1': 1, 'Meal Plan 2': 2, 'Meal Plan 3': 3}
room_map = {'Room_Type 1': 0, 'Room_Type 2': 1, 'Room_Type 3': 2, 'Room_Type 4': 3, 'Room_Type 5': 4, 'Room_Type 6': 5, 'Room_Type 7': 6}
segment_map = {'Online': 0, 'Offline': 1, 'Corporate': 2, 'Complementary': 3, 'Aviation': 4}

df['type of meal'] = df['type of meal'].map(meal_map)
df['room type'] = df['room type'].map(room_map)
df['market segment type'] = df['market segment type'].map(segment_map)

df['date of reservation'] = pd.to_datetime(df['date of reservation'], errors='coerce').dt.dayofyear

df = df.dropna()

#-------------- Feature Selection and Engineering: ---------------
X = df.drop('booking status', axis=1)
y = df['booking status'].map({'Not_Canceled': 0, 'Canceled': 1})

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#------------------- Data Splitting: --------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Training the Model:
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

#------------------ Save Model and Scaler: ------------------
with open('rf_model.sav', 'wb') as f:
    pickle.dump(rf_model, f)

with open('scaler.sav', 'wb') as f:
    pickle.dump(scaler, f)

print("Model and Scaler Saved")
