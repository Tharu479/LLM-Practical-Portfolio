# Lab 03 - Developing a Tiny Transformer Language Model

## Objective

To understand and implement a Tiny Transformer language model capable of generating stories using the TinyStories dataset.

---

## Dataset

**Dataset:** TinyStories

**Source:** Hugging Face Dataset Library

The TinyStories dataset was loaded and explored to understand story structure, text patterns, and dataset characteristics.

---

## Tools and Libraries

- Python
- PyTorch
- Hugging Face Datasets
- Matplotlib
- Gradio

---

## Tasks Completed

### 1. Load the Dataset

Loaded the TinyStories dataset and explored sample stories. Dataset information and story lengths were analyzed to understand the structure of the training data.

### 2. Preprocess the Text

A subset of stories was selected and converted into character-level tokens. A vocabulary was created and each character was mapped to a unique integer index.

### 3. Prepare Training Data

Input sequences and corresponding target sequences were created for next-character prediction. Training batches were generated for model training.

### 4. Build the Transformer Architecture

Implemented the following Transformer components:

- Token Embeddings
- Positional Embeddings
- Self-Attention Head
- Multi-Head Attention
- Feed Forward Network
- Residual Connections
- Layer Normalization

### 5. Initialize the Model

Configured model hyperparameters and initialized:

- Tiny Transformer Model
- Cross-Entropy Loss
- Adam Optimizer

### 6. Train the Model

The model was trained using next-character prediction. Loss was calculated using cross-entropy and model parameters were updated through backpropagation.

### 7. Monitor Training

Training loss was recorded throughout the training process and visualized using a loss curve.

### 8. Evaluate the Model

Model performance was evaluated using:

- Final Loss
- Perplexity Score

#### Results

- Final Loss: **1.537**
- Perplexity: **4.651**

### 9. Generate Stories

The trained model generated stories from user prompts.

#### Example Prompt

```text
The little rabbit
```

The model generated a short story continuation based on the prompt.

### 10. Experience with Model Settings

Different Transformer configurations were explored through changes in:

- Number of Transformer Layers
- Number of Attention Heads
- Training Epochs

#### Observation

Increasing the number of Transformer layers, attention heads, and training epochs generally improved generated text quality and reduced loss. However, higher settings increased training time and computational requirements.

### 11. Save the Trained Model

The trained model parameters were saved for future use:

```text
tiny_transformer.pth
```

---

## Optional Extension - Gradio Interface

A Gradio-based web interface was developed to allow users to enter custom prompts and generate stories interactively using the trained Tiny Transformer model.

Features:

- Story Prompt Input
- Interactive Story Generation
- User-Friendly Web Interface

---

## Screenshots

The following screenshots are included:

- Dataset Loading
- Training Loss Curve
- Evaluation Results
- Generated Story Output
- Gradio Interface

---

## Learning Outcomes

Through this lab, I learned:

- The architecture of Transformer models
- Character-level tokenization
- Self-attention and multi-head attention mechanisms
- Next-token prediction
- Language model training using PyTorch
- Story generation using Transformer-based models
- Model evaluation using loss and perplexity
- Building an interactive Gradio interface

---

## Conclusion

A Tiny Transformer language model was successfully developed, trained, evaluated, and used to generate stories from custom prompts. The experiment provided practical experience with Transformer architectures and modern language model development techniques.
