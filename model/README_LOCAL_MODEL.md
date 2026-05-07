# Local Model Usage Guide

## Overview
This project now supports using locally stored model files instead of downloading from HuggingFace. The model files are located in the `federated-learning/model/` directory.

## Model Files
The following files should be placed in `federated-learning/model/`:

1. **model_quantized.onnx** - Quantized ONNX model for inference
2. **vocab.txt** - Tokenizer vocabulary file

## How It Works

### Automatic Detection
The code automatically detects and uses local model files if they exist:

1. **Backend (app.py)**:
   - Checks for `model_quantized.onnx` first
   - Loads ONNX model using ONNX Runtime for inference
   - Falls back to HuggingFace if local model not found

2. **Model Module (model.py)**:
   - Checks for local model files
   - Creates PyTorch model architecture compatible with local model
   - Falls back to HuggingFace if local model not found

3. **Data Module (data.py)**:
   - Checks for local `vocab.txt` file
   - Uses local tokenizer vocabulary if available
   - Falls back to HuggingFace tokenizer if not found

4. **Federated Learning Client (client.py)**:
   - Checks for local model files
   - Uses local model for training if available
   - Falls back to HuggingFace if not found

5. **Tests (test_model.py)**:
   - Checks for local tokenizer vocabulary
   - Uses local vocab file if available
   - Falls back to HuggingFace if not found

## Setup Instructions

### Option 1: Using Local Model Files
1. Place your model files in `federated-learning/model/`:
   - `model_quantized.onnx`
   - `vocab.txt`

2. Run the application as usual:
   ```bash
   # Backend
   cd backend
   python app.py

   # Federated Learning Server
   cd federated-learning
   python server.py

   # Federated Learning Client
   cd federated-learning
   python client.py --client_id 0
   ```

3. The application will automatically detect and use the local model files.

### Option 2: Using HuggingFace (Default)
If no local model files are found, the application will automatically download from HuggingFace:

1. Ensure `federated-learning/model/` is empty or doesn't contain the model files
2. Run the application as usual
3. The application will download the model from HuggingFace on first run

## Model Compatibility

### ONNX Model Requirements
- The ONNX model should be compatible with DistilBERT architecture
- Should have 7 output classes (for mental health classification)
- Should be quantized for efficient inference

### PyTorch Model Requirements
- The PyTorch model architecture should match the ONNX model
- Should use DistilBertForSequenceClassification
- Should have the same number of labels (7 for mental health classification)

## Environment Variables

The following environment variables can be used to customize model loading:

- `MODEL_NAME`: HuggingFace model name (default: `distilbert-base-uncased`)
- `MODEL_PATH`: Path to federated model checkpoint (default: `./federated-learning/model/global_model.pt`)

## Troubleshooting

### Local Model Not Detected
1. Check that model files are in the correct location: `federated-learning/model/`
2. Verify file names are exactly: `model_quantized.onnx` and `vocab.txt`
3. Check file permissions

### ONNX Model Loading Error
1. Ensure ONNX Runtime is installed: `pip install onnxruntime`
2. Verify the ONNX model is valid: `python -c "import onnx; onnx.load('federated-learning/model/model_quantized.onnx')"`
3. Check that the model is compatible with your hardware (CPU/GPU)

### Tokenizer Loading Error
1. Verify `vocab.txt` exists and is valid
2. Check that the vocab file matches the model architecture
3. Try using HuggingFace tokenizer as fallback

## Performance Notes

### Local Model Benefits
- **Faster startup**: No download time
- **Offline capability**: No internet required
- **Consistent results**: Same model across all deployments
- **Privacy**: No external API calls

### ONNX vs PyTorch
- **ONNX**: Optimized for inference, faster execution
- **PyTorch**: Required for training in federated learning
- The backend uses ONNX for inference, clients use PyTorch for training

## Example Usage

### Backend Inference
```python
from backend.app import load_model, predict_text

# Load model (automatically uses local files if available)
load_model()

# Make prediction
result = predict_text("I'm feeling anxious today")
print(result)
```

### Federated Learning Training
```python
from federated-learning.client import MentalHealthClient

# Client automatically uses local model if available
client = MentalHealthClient(client_id=0)

# Train locally
updated_params, samples, metrics = client.fit(parameters, config)
```

## Notes
- The local model files are not included in this repository
- You need to provide your own model files
- The code maintains backward compatibility with HuggingFace models
- All changes are transparent to the user - the application works the same way
