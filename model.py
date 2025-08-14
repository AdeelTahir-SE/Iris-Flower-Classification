from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
import pandas as pd

df=pd.read_csv("./Iris.csv")
features=df.iloc[:,0:-1]
labels=df.iloc[:,-1]

labels = pd.Categorical(labels)
labels = labels.codes
# Turn response variable into one-hot response vector
labels = to_categorical(labels)

X_train, X_temp, y_train, y_temp = train_test_split(
    features, labels, test_size=0.4, random_state=42
)  

X_dev, X_test, y_dev, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)


model=Sequential(
    [
        Dense(30,activation="relu"),
        Dense(3,activation="softmax")
    ]
)
model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)
model.fit(
    X_train,y_train,
    validation_data=(X_dev,y_dev),

    epochs=100
)




