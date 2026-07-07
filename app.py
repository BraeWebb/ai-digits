from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import json

app = Flask(__name__)

# Global variables to store model and intermediate layer models
model = None
layer_models = []

def create_and_train_model():
    """Create and train a simple neural network for digit classification."""
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Resize images to 16x16 for faster processing and simpler visualization
    x_train_resized = tf.image.resize(x_train[..., np.newaxis], [16, 16]).numpy().squeeze()
    x_test_resized = tf.image.resize(x_test[..., np.newaxis], [16, 16]).numpy().squeeze()

    # Normalize pixel values
    x_train_resized = x_train_resized.astype('float32') / 255.0
    x_test_resized = x_test_resized.astype('float32') / 255.0

    # Flatten images
    x_train_flat = x_train_resized.reshape(-1, 16 * 16)
    x_test_flat = x_test_resized.reshape(-1, 16 * 16)

    print("Building model...")
    model = keras.Sequential([
        layers.Input(shape=(256,)),
        layers.Dense(64, activation='relu', name='hidden1'),
        layers.Dense(32, activation='relu', name='hidden2'),
        layers.Dense(10, activation='softmax', name='output')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("Training model...")
    model.fit(
        x_train_flat, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test_flat, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save model
    model.save('digit_classifier.h5')
    print("Model saved!")

    return model

def load_or_train_model():
    """Load existing model or train a new one."""
    if os.path.exists('digit_classifier.h5'):
        print("Loading existing model...")
        model = keras.models.load_model('digit_classifier.h5')
        # Explicitly build the model with input shape
        model.build((None, 256))
        return model
    else:
        return create_and_train_model()

def create_layer_models(model):
    """Create models that output intermediate layer activations."""
    layer_models = []
    for i, layer in enumerate(model.layers):
        layer_model = keras.Model(
            inputs=model.inputs,
            outputs=layer.output
        )
        layer_models.append(layer_model)
    return layer_models

@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receive image data and return prediction with all layer activations."""
    try:
        data = request.json
        image_data = np.array(data['image'], dtype=np.float32)

        # Ensure image is 16x16
        if image_data.shape != (16, 16):
            return jsonify({'error': 'Image must be 16x16'}), 400

        # Flatten image
        image_flat = image_data.reshape(1, -1)

        # Get activations for each layer
        activations = []
        for layer_model in layer_models:
            activation = layer_model.predict(image_flat, verbose=0)[0]
            activations.append(activation.tolist())

        # Get prediction
        prediction = model.predict(image_flat, verbose=0)[0]
        predicted_digit = int(np.argmax(prediction))

        # Get network structure
        layer_info = []
        for i, layer in enumerate(model.layers):
            layer_info.append({
                'name': layer.name,
                'size': int(layer.output.shape[-1]),
                'activations': activations[i]
            })

        return jsonify({
            'predicted_digit': predicted_digit,
            'probabilities': prediction.tolist(),
            'layers': layer_info,
            'input': image_data.flatten().tolist()
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Return information about the model structure."""
    try:
        layer_info = []
        for layer in model.layers:
            layer_info.append({
                'name': layer.name,
                'size': int(layer.output.shape[-1]),
                'type': layer.__class__.__name__
            })

        return jsonify({
            'input_size': 256,
            'layers': layer_info
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Initializing neural network...")
    model = load_or_train_model()

    # Ensure model is built by making a dummy prediction
    print("Building model...")
    dummy_input = np.zeros((1, 256), dtype=np.float32)
    _ = model.predict(dummy_input, verbose=0)

    layer_models = create_layer_models(model)
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
