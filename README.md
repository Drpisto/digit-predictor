# Digit Predictor

A simple desktop app that predicts handwritten digits using a trained CNN model.

## Demo

![Digit Predictor UI](screenshot.png)

## Features

- Load any PNG image of a handwritten digit
- Predicts the digit (0–9) using a trained neural network
- Shows a probability bar chart for all digits

## Requirements

```bash
sudo pacman -S python python-tk python-pillow python-matplotlib
pip install torch torchvision
```

## Usage


1. Run the app:

```bash
python ui.py
```

2. Click **Open Image** → select a PNG image 28*28 pixle
3. Click **Predict** → see the result

## Project Structure

```
digit-predictor/
├── ui.py            # GUI interface
├── test_png.py      # Image preprocessing & prediction
├── network.py       # Model training script
└── best_model.pth   # Trained model weights (
```

## Model

CNN trained on the MNIST dataset with ~99% accuracy.

## License

MIT
