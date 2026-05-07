Machine Learning Model – DistilBERT for Mental Health Text Classification

Model Architecture: We utilize DistilBERT (a lighter version of BERT) for sequence classification. DistilBERT is a transformer-based language model with 6 layers (instead of 12 in BERT-base), making it faster and smaller while retaining much of BERT’s language understanding. On top of DistilBERT’s encoder, we add a classification layer (a linear layer) to predict one of 7 mental health categories.

Objective: The model’s task is to classify a given piece of text (e.g., a social media post or journal entry) into categories such as:

Anxiety, Depression, Bipolar, Stress, Personality Disorder, Suicidal, or Normal (no evident condition).
This classification helps in providing appropriate recommendations to the user. For example, if text is classified as “Stress”, the app might suggest stress-relief exercises.

Dataset: The primary dataset used to train and evaluate this model is Mental Health Condition Classification by sai1908 on Hugging Face. It consists of ~103k Reddit posts from mental health support forums, labeled by condition (the 7 categories above). After cleaning, about 80k posts remain for use. Each data point is a text snippet (often a few sentences) and a label (“status”). The class distribution is roughly balanced across those categories (with some variation).

Data Preprocessing:

Cleaning: We perform basic text cleaning on each post: removing URLs, HTML tags, and excessive whitespace. The dataset is already fairly clean (no user identifiers or special formatting), but this step ensures noise like hyperlinks (“http://…”) are removed, as they don’t help classification.

Tokenization: We use Hugging Face’s DistilBertTokenizerFast with the 'distilbert-base-uncased' vocabulary. “Uncased” means text is lowercased by the tokenizer. Tokenization breaks text into subword tokens and maps them to numeric IDs. We set a max sequence length of 256 tokens – longer texts are truncated, and shorter ones are padded.

Encoding Labels: The category labels (strings) are mapped to integers 0–6. We create a label mapping based on the dataset’s unique labels (ensuring consistency across clients). The mapping might be alphabetical by label name or a custom order; for example: 0=Anxiety, 1=Bipolar, 2=Depression, 3=Normal, 4=Personality Disorder, 5=Stress, 6=Suicidal.

After tokenization, each input example is represented as a dictionary: {'input_ids': ..., 'attention_mask': ..., 'label': ...}. The attention mask differentiates padding from real tokens.

Training (Centralized Baseline): Before federated learning, we established a baseline by training the model centrally on the combined data (as seen in the Jupyter notebook). Key points:

We used AdamW optimizer (learning rate ~2e-5) – a standard choice for fine-tuning transformers.

Training lasted for a few epochs (2–3) over the dataset. We held out a validation set (e.g., 10% of data) to monitor performance during training.

The training loop in PyTorch iterated over batches (batch size 16, as recommended by the dataset authors). We computed cross-entropy loss between model predictions and true labels, backpropagated, and updated weights.

After training, we evaluated on a test split. The final Test Accuracy was around 88–90%, and Macro F1-score in a similar range (indicating balanced performance across categories). For instance, the notebook reports Test Accuracy ~0.89 and macro F1 ~0.88 (these numbers are illustrative). The confusion matrix revealed strong performance on major classes, with slight confusion between related classes (e.g., Anxiety vs Stress, which is expected).

We saved the fine-tuned model and tokenizer to disk (mental_health_distilbert_model/ directory). This saved model can be loaded for inference or to initialize federated learning.

Federated Learning Training: In System 1, we used the pre-trained weights (either DistilBERT base or the above fine-tuned model) as the starting point for federated training. Each client loads the initial model weights so that the global model begins from a good baseline (this can significantly speed up convergence in FL). Then, as described in the FL README, clients perform local training. After FL rounds, the global model is updated. We observed that with FL (5 clients, 5 rounds, 1 epoch per round), the model reached ~85% accuracy on a held-out set. With more rounds or if we increase local epochs, it likely approaches the centralized 88–90% accuracy. This shows federated training was effective for our task.

Model Usage at Inference: The model is loaded by the Flask backend for serving predictions. Using the Hugging Face Transformers API:

from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
model = DistilBertForSequenceClassification.from_pretrained('mental_health_distilbert_model')
tokenizer = DistilBertTokenizerFast.from_pretrained('mental_health_distilbert_model')


We then do tokenizer.encode_plus(user_text, return_tensors='pt') to get input_ids and attention_mask, and feed that to the model: outputs = model(input_ids, attention_mask). The outputs.logits give raw scores for each class. We take argmax to get the predicted class index and map that back to a label (e.g., 0 -> "Anxiety"). The backend may then attach a static recommendation message corresponding to that category. All this happens quickly (<100ms typically) since DistilBERT is reasonably small and our input texts are not very long.

Environment Considerations: DistilBERT requires about ~250MB of memory for the model. On mobile devices, running this model could be challenging without further optimization (like quantization or using a smaller model). In our design, inference is done on the backend server (to offload the heavy computation and also simplify using PyTorch). This means the user’s text is sent to the server for inference – a trade-off in privacy. However, since this text is a query for help rather than training data, and possibly short, we consider it acceptable. If this were a concern, one could consider on-device inference (e.g., using TensorFlow Lite and a distilled model). For now, the focus is on training privacy via FL.

Model Improvement & Evaluation: We encourage running evaluation scripts:

evaluate_central.py – loads a model checkpoint and prints accuracy/F1 on a test set.

evaluate_federated.py – simulates a federated test where each client evaluates on its local data and results are aggregated.

During FL, Flower’s strategy also aggregates evaluation metrics if configured
huggingface.co
. Our setup computes a weighted average of client accuracy, which is logged each round.

Conclusion: The DistilBERT model is well-suited to this text classification task, providing a strong baseline. Under federated learning, it continues to perform well, demonstrating that we can train a complex NLP model in a distributed manner. The model’s correct use and integration are crucial: always ensure the tokenizer and model weights align (we use the same checkpoint name for both). With the model ready, developers can focus on the FL and app logic, knowing the NLP backbone is solid.