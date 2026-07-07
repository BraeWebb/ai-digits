# Neural Network Visualizer - Interactive Digit Classifier

An educational web application that demonstrates how neural networks work by allowing students to draw digits and see the network's activations in real-time.

## Features

- **Interactive Drawing Canvas**: Draw digits 0-9 with your mouse or touch
- **Real-Time Neural Network Visualization**: Watch neurons activate as the network processes your input
- **Live Predictions**: See the network's confidence for each digit (0-9)
- **Educational Interface**: Learn about each layer's role in the classification process

## Architecture

- **Backend**: Python Flask server with TensorFlow/Keras
- **Neural Network**:
  - Input Layer: 256 neurons (16×16 pixels)
  - Hidden Layer 1: 64 neurons (ReLU activation)
  - Hidden Layer 2: 32 neurons (ReLU activation)
  - Output Layer: 10 neurons (Softmax activation)
- **Frontend**: Vanilla HTML/CSS/JavaScript with Canvas API

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

1. Start the Flask server:
```bash
python app.py
```

2. On first run, the application will:
   - Download the MNIST dataset
   - Train the neural network (takes ~2-3 minutes)
   - Save the model as `digit_classifier.h5`

3. On subsequent runs, it will load the saved model immediately

4. Open your browser and navigate to:
```
http://localhost:5000
```

## How to Use

1. **Draw a Digit**: Click and drag on the canvas to draw a digit (0-9)
2. **Watch the Network**: Observe how neurons in each layer activate
3. **See the Prediction**: The predicted digit and confidence levels appear on the left
4. **Try Again**: Click "Clear Canvas" to draw a new digit

## What Students Will Learn

- How input data (pixels) is fed into a neural network
- How neurons in hidden layers detect patterns and features
- How activation levels represent the network's internal state
- How the output layer produces predictions with confidence scores
- The relationship between drawing clarity and prediction confidence

## API Endpoints

- `GET /` - Serves the main web interface
- `POST /predict` - Accepts a 16×16 image array and returns predictions with layer activations
- `GET /model_info` - Returns information about the model architecture

## Technical Details

- **Input Processing**: 16×16 pixel drawings are normalized to 0-1 range
- **Visualization**: Neuron brightness indicates activation level
- **Real-time Updates**: Predictions update automatically when you stop drawing
- **Responsive Design**: Works on desktop and mobile devices

## File Structure

```
.
├── app.py                 # Flask backend and neural network
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html        # Frontend interface
└── digit_classifier.h5   # Trained model (generated on first run)
```

## Troubleshooting

**Issue**: Model training takes too long
- **Solution**: The first run trains the model (2-3 minutes). Subsequent runs are instant.

**Issue**: Poor prediction accuracy
- **Solution**: Draw digits larger and clearer. Center them in the canvas.

**Issue**: Port 5000 already in use
- **Solution**: Change the port in `app.py` (last line) to a different number.

## Educational Extensions

Ideas to extend this project for deeper learning:

1. Add more layers and compare performance
2. Visualize the learned weights and filters
3. Add dropout or regularization and show the effect
4. Create a confusion matrix from multiple test inputs
5. Allow students to adjust learning parameters

## License

MIT License - Feel free to use for educational purposes!
