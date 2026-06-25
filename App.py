# app.py
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import base64
from PIL import Image
import io

app = Flask(__name__)

# Load the trained model
model = load_model('handwritten_digit_model.h5')

def preprocess_image(image_data):
    """
    Converts base64 image data to a numpy array, resizes it,
    and normalizes the pixel values for the model.
    """
    # Decode the image data
    image_bytes = base64.b64decode(image_data)
    img = Image.open(io.BytesIO(image_bytes))
    
    # Convert to grayscale, resize to 28x28
    img = img.convert('L')
    img = img.resize((28, 28))
    
    # Invert colors (MNIST digits are white on black)
    img = np.invert(img)
    
    # Convert to numpy array and normalize
    img_array = np.array(img)
    img_array = img_array.astype('float32') / 255.0
    
    # Reshape for the model: (1, 28, 28, 1)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = np.expand_dims(img_array, axis=-1)
    
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    image_data = data['image'].split(',')[1]  # Extract base64 part
    
    processed_image = preprocess_image(image_data)
    
    # Make a prediction
    prediction = model.predict(processed_image)
    predicted_digit = np.argmax(prediction)
    
    return jsonify({'prediction': int(predicted_digit)})

if __name__ == '__main__':
    app.run(debug=True)