# Importing Essential Libraries
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2
import warnings
warnings.filterwarnings("ignore")
#Load Model
model=tf.keras.models.load_model("ann_model.keras", compile=False)
# Title
st.title("Digit Recognition System!!")
# Upload Image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    # Open The Image
    image=Image.open(uploaded_file).convert('L')
    # L --> Luminance -> Image will contain only shades of gray
    st.image(image, caption="Uploaded Image", width=150)
    # Convert Image to Array
    img=np.array(image)
    # Resize Image to 28x28
    img=cv2.resize(img,(28,28))
    # Invert Image Colors used when we have to predict white digits on black background
    #img=255-img
    # Normalize Image
    img=img/255.0
    # Reshape Image
    img=img.reshape(1,28,28)
    #  Predict Digit
    prediction=model.predict(img)
    res=np.argmax(prediction)
    st.success(f"The Predicted Digit is: {res}")