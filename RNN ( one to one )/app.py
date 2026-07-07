# ==========================================
# One-to-One RNN
# Handwritten Digit Recognition using SimpleRNN
# ==========================================

# Import Libraries

import os
import numpy as np
import streamlit as st

from PIL import Image

from tensorflow.keras.models import Sequential, load_model

from tensorflow.keras.layers import SimpleRNN
from tensorflow.keras.layers import Dense

from tensorflow.keras.datasets import mnist



# ==========================================
# Configuration
# ==========================================

MODEL = "mnist_rnn.keras"

EPOCHS = 10

BATCH_SIZE = 64



# ==========================================
# Train Model
# ==========================================

def train_model():

    print("Loading MNIST Dataset...")

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print("Training Images :", x_train.shape)

    print("Testing Images :", x_test.shape)



    # Normalize

    x_train = x_train.astype("float32") / 255.0

    x_test = x_test.astype("float32") / 255.0



    print()

    print("Building Model...")



    model = Sequential()



    model.add(

        SimpleRNN(

            128,

            input_shape=(28, 28)

        )

    )



    model.add(

        Dense(

            64,

            activation="relu"

        )

    )



    model.add(

        Dense(

            10,

            activation="softmax"

        )

    )



    model.compile(

        optimizer="adam",

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )



    model.summary()



    print()

    print("Training Started...\n")



    history = model.fit(

        x_train,

        y_train,

        validation_split=0.2,

        epochs=EPOCHS,

        batch_size=BATCH_SIZE

    )



    print()

    print("Saving Model...")



    model.save(MODEL)



    print("Model Saved Successfully!")



    print()

    print("Evaluating Model...")



    loss, accuracy = model.evaluate(

        x_test,

        y_test,

        verbose=1

    )



    print()

    print("Test Accuracy :", accuracy)

    # ==========================================
# Predict Digit
# ==========================================

def predict_digit(image):

    model = load_model(MODEL)

    # Convert image to grayscale
    image = image.convert("L")

    # Resize to MNIST size
    image = image.resize((28, 28))

    # Convert to numpy
    image = np.array(image)

    # Invert colors if background is white
    if np.mean(image) > 127:
        image = 255 - image

    # Normalize
    image = image.astype("float32") / 255.0

    # Reshape for RNN
    image = image.reshape(1, 28, 28)

    # Prediction
    prediction = model.predict(
        image,
        verbose=0
    )

    digit = np.argmax(prediction)

    confidence = prediction[0][digit]

    return digit, confidence


# ==========================================
# Train Model if Needed
# ==========================================

if not os.path.exists(MODEL):

    train_model()


# ==========================================
# Streamlit UI
# ==========================================

st.title("Handwritten Digit Recognition")

st.write("One-to-One RNN using MNIST Dataset")

uploaded_file = st.file_uploader(

    "Upload Digit Image",

    type=["png", "jpg", "jpeg"]

)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(

        image,

        caption="Uploaded Image",

        width=200

    )

    if st.button("Predict"):

        digit, confidence = predict_digit(image)

        st.success(f"Predicted Digit : {digit}")

        st.write(

            "Confidence :",

            round(confidence * 100, 2),

            "%"

        )