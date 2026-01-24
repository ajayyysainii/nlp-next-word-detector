# How Next Word Prediction Works - Complete Guide

## Table of Contents
1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Training Process](#training-process)
4. [Model Architecture](#model-architecture)
5. [Prediction Process](#prediction-process)
6. [Original vs Improved Version](#original-vs-improved-version)
7. [Step-by-Step Workflow](#step-by-step-workflow)
8. [Technical Deep Dive](#technical-deep-dive)
9. [Usage Guide](#usage-guide)
10. [Troubleshooting](#troubleshooting)

---

## Overview

This project implements a **next-word prediction system** using Deep Learning and Natural Language Processing. Given a sequence of words, the model predicts what word is most likely to come next.

**Example:**
- Input: `"what a strenuous"`
- Output: `"career"`

The system uses an **LSTM (Long Short-Term Memory)** neural network trained on Franz Kafka's "The Metamorphosis" text to learn word patterns and predict the next word in a sequence.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     TRAINING PHASE                          │
├─────────────────────────────────────────────────────────────┤
│  Raw Text File                                              │
│       ↓                                                     │
│  Text Cleaning & Preprocessing                              │
│       ↓                                                     │
│  Tokenization (word → integer mapping)                      │
│       ↓                                                     │
│  Sequence Generation (sliding window)                       │
│       ↓                                                     │
│  LSTM Model Training                                        │
│       ↓                                                     │
│  Save: model.h5 + tokenizer.pkl                            │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    PREDICTION PHASE                         │
├─────────────────────────────────────────────────────────────┤
│  User Input Text                                            │
│       ↓                                                     │
│  Load Model + Tokenizer                                     │
│       ↓                                                     │
│  Extract Context Window (last 5 words)                      │
│       ↓                                                     │
│  Tokenize Input                                             │
│       ↓                                                     │
│  Model Prediction (probability distribution)                │
│       ↓                                                     │
│  Decode Token → Word                                        │
│       ↓                                                     │
│  Display Predicted Word                                     │
└─────────────────────────────────────────────────────────────┘
```

---

## Training Process

### 1. **Data Loading**
```python
file = open("metamorphosis_clean.txt", "r", encoding="utf8")
lines = file.readlines()
data = ' '.join(lines)
```
- Loads the entire text file
- Joins all lines into a single string

### 2. **Text Cleaning**
```python
# Remove newlines, carriage returns, special characters
data = data.replace('\n', '').replace('\r', '').replace('\ufeff', '')

# Remove punctuation
translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
data = data.translate(translator).lower()

# Normalize spaces
data = ' '.join(data.split())
```

**What happens:**
- Original: `"One morning, when Gregor Samsa woke from troubled dreams, he found"`
- After cleaning: `"one morning when gregor samsa woke from troubled dreams he found"`

### 3. **Tokenization**
```python
tokenizer = Tokenizer()
tokenizer.fit_on_texts([data])
sequence_data = tokenizer.texts_to_sequences([data])[0]
```

**Creates a vocabulary mapping:**
```
Word      → Token ID
"one"     → 45
"morning" → 123
"when"    → 67
"gregor"  → 8
...
```

**Example conversion:**
- Input: `"one morning when gregor"`
- Tokens: `[45, 123, 67, 8]`

### 4. **Sequence Generation (Improved Model)**

The improved version uses a **sliding window of 5 words**:

```python
context_window = 5
for i in range(context_window, len(sequence_data)):
    seq = sequence_data[i - context_window:i + 1]
    sequences.append(seq)
```

**Example:**
```
Text: "one morning when gregor samsa woke from troubled dreams he found himself"
Tokens: [45, 123, 67, 8, 56, 234, 12, 89, 145, 23, 78, 90]

Generated Sequences:
Input (5 words)           → Target (6th word)
[45, 123, 67, 8, 56]     → 234    ("one morning when gregor samsa" → "woke")
[123, 67, 8, 56, 234]    → 12     ("morning when gregor samsa woke" → "from")
[67, 8, 56, 234, 12]     → 89     ("when gregor samsa woke from" → "troubled")
...
```

### 5. **Data Preparation**
```python
X = sequences[:, :-1]  # First 5 words (input)
y = sequences[:, -1]   # 6th word (target)

# Convert target to one-hot encoding
y = to_categorical(y, num_classes=vocab_size)
```

**Shape example:**
- X: `(10000, 5)` - 10,000 training samples, each with 5 input words
- y: `(10000, 2500)` - 10,000 targets, one-hot encoded for 2500 vocab words

### 6. **Model Training**
```python
model.fit(
    X, y,
    epochs=200,
    batch_size=32,
    callbacks=[checkpoint, reduce_lr],
    validation_split=0.1
)
```

The model learns patterns like:
- After "what a strenuous" → usually comes "career"
- After "collection of textile" → usually comes "samples"

---

## Model Architecture

### Improved Model (5-Word Context)

```python
model = Sequential([
    Embedding(vocab_size, 128, input_length=5),
    LSTM(256, return_sequences=True, dropout=0.2),
    LSTM(256, dropout=0.2),
    Dense(512, activation='relu'),
    Dropout(0.3),
    Dense(vocab_size, activation='softmax')
])
```

**Layer-by-layer breakdown:**

#### 1. **Embedding Layer** `(vocab_size, 128, input_length=5)`
- Converts word tokens into dense 128-dimensional vectors
- Input: 5 token IDs → Output: 5×128 matrix
- Learns semantic relationships between words

**Example:**
```
Token 45 ("one") → [0.23, -0.45, 0.67, ..., 0.12] (128 numbers)
Similar words get similar vectors
```

#### 2. **LSTM Layer 1** `(256 units, return_sequences=True)`
- Processes the sequence while maintaining memory
- Captures long-term dependencies
- Outputs a sequence (needed for next LSTM)
- **Dropout 0.2** prevents overfitting

**What it learns:**
- "morning" often follows "one"
- "gregor" is a character name (appears frequently with certain patterns)

#### 3. **LSTM Layer 2** `(256 units)`
- Further processes the sequence
- Outputs a single 256-dimensional vector summarizing the entire context
- **Dropout 0.2**

#### 4. **Dense Layer** `(512 units, ReLU)`
- Learns complex non-linear patterns
- Transforms LSTM output into rich feature representation

#### 5. **Dropout** `(0.3)`
- Randomly drops 30% of connections during training
- Prevents overfitting to training data

#### 6. **Output Layer** `(vocab_size, softmax)`
- Produces probability distribution over all vocabulary words
- Softmax ensures probabilities sum to 1.0

**Output example:**
```
Word       Probability
"career"   → 0.45 (45%)
"job"      → 0.12 (12%)
"life"     → 0.08 (8%)
"damages"  → 0.03 (3%)
...
Total: 1.00 (100%)
```

---

## Prediction Process

### Step-by-Step Example

**User Input:** `"what a strenuous career it is"`

#### 1. **Extract Context (Last 5 Words)**
```python
words = text.split()
words = words[-5:]  # ["what", "a", "strenuous", "career", "it"]
```

#### 2. **Convert to Lowercase**
```python
words = [w.lower() for w in words]
# ["what", "a", "strenuous", "career", "it"]
```

#### 3. **Tokenize**
```python
sequence = tokenizer.texts_to_sequences([' '.join(words)])[0]
# Example: [156, 23, 789, 234, 67]
```

#### 4. **Pad if Needed**
If input has fewer than 5 words:
```python
if len(sequence) < 5:
    sequence = [0] * (5 - len(sequence)) + sequence
# Padding ensures consistent input shape
```

#### 5. **Model Prediction**
```python
pred_probs = model.predict(sequence[None, :])
# Returns probability distribution: shape (1, vocab_size)
```

**Example output:**
```
[0.001, 0.002, ..., 0.45, ..., 0.003]
         ↑
    Index 1234 has highest probability (0.45)
```

#### 6. **Get Top Prediction**
```python
preds = np.argmax(pred_probs, axis=-1)[0]
# Returns: 1234 (token ID with highest probability)
```

#### 7. **Decode to Word**
```python
for word, token_id in tokenizer.word_index.items():
    if token_id == preds:
        predicted_word = word
        break
# Returns: "is"
```

**Final Result:**
- Input: `"what a strenuous career it is"`
- Predicted: `"that"`

---

## Original vs Improved Version

### Original Model (1-Word Context)

**Sequence Generation:**
```python
for i in range(1, len(sequence_data)):
    words = sequence_data[i-1:i+1]  # Only 2 words: input + target
    sequences.append(words)
```

**Example:**
```
Input → Target
"one" → "morning"
"morning" → "when"
"when" → "gregor"
```

**Problems:**
- ❌ No context beyond single word
- ❌ Can't learn phrase patterns
- ❌ Predictions often random-seeming
- ❌ "what a strenuous" → only uses "strenuous" → predicts "damages" (wrong)

### Improved Model (5-Word Context)

**Sequence Generation:**
```python
for i in range(5, len(sequence_data)):
    seq = sequence_data[i-5:i+1]  # 6 words: 5 input + 1 target
    sequences.append(seq)
```

**Example:**
```
Input (5 words)              → Target
"one morning when gregor samsa" → "woke"
"what a strenuous career it"   → "is"
```

**Benefits:**
- ✅ Understands context from multiple words
- ✅ Learns phrase-level patterns
- ✅ More coherent predictions
- ✅ "what a strenuous" → uses all 3 words → predicts "career" (correct!)

---

## Step-by-Step Workflow

### Training the Model

1. **Open** `Next_Word_Prediction_Improved.ipynb`

2. **Run Cell 1:** Import libraries
   - TensorFlow/Keras for deep learning
   - NumPy for numerical operations
   - Pickle for saving tokenizer

3. **Run Cell 2:** Load and clean text
   - Loads `metamorphosis_clean.txt`
   - Removes punctuation, lowercase
   - Normalizes whitespace

4. **Run Cell 3:** Tokenize
   - Creates word→number mapping
   - Saves `tokenizer1.pkl`

5. **Run Cell 4:** Generate sequences
   - Creates training samples with 5-word context
   - ~10,000+ sequences

6. **Run Cell 5:** Prepare data
   - Splits into X (input) and y (target)
   - One-hot encodes targets

7. **Run Cell 6:** Build model
   - Creates LSTM architecture
   - Displays model summary

8. **Run Cell 7:** Train model (takes 10-30 minutes)
   - 200 epochs
   - Monitors loss
   - Saves best model to `nextword1.h5`

9. **Run Cell 8:** Plot training curves
   - Visualizes loss over time
   - Saves `training_loss.png`

### Using the Predictor

1. **Open** `Predictions_Improved.ipynb`

2. **Run Cell 1:** Load model and define prediction function
   - Checks for `nextword1.h5` and `tokenizer1.pkl`
   - Loads model
   - Defines `predict_next_word()` function

3. **Run Cell 2:** Interactive loop
   - Prompts for user input
   - Displays predicted next word
   - Type "stop" to exit

---

## Technical Deep Dive

### Why LSTM?

**LSTM (Long Short-Term Memory)** networks are designed to remember long sequences:

```
Traditional RNN Problem:
"One morning" ... (100 words later) ... "Gregor woke"
❌ Forgets early context → can't connect "morning" to "woke"

LSTM Solution:
Uses memory cells to maintain important information
✅ Remembers "morning" even after 100 words
```

**LSTM Cell Structure:**
- **Forget Gate:** Decides what to remove from memory
- **Input Gate:** Decides what new info to store
- **Output Gate:** Decides what to output
- **Cell State:** Long-term memory

### One-Hot Encoding

Converts categorical targets to binary vectors:

```python
vocab_size = 2500
target_word_id = 234

one_hot = [0, 0, 0, ..., 1, ..., 0]  # 1 at index 234, rest zeros
          ↑
        Index 234
```

**Why?**
- Neural networks need numerical input
- Treats each word as equally different (no ordinal relationship)

### Softmax Activation

Converts raw scores to probabilities:

```
Raw scores:  [2.3, -1.2, 4.5, 0.8]
              ↓ softmax ↓
Probabilities: [0.15, 0.00, 0.83, 0.03]  (sum = 1.0)
```

### Dropout

Randomly disables neurons during training:

```
Training step 1: Use neurons [1, 3, 5, 7, 8]
Training step 2: Use neurons [2, 3, 4, 6, 9]
...

Result: Forces network to learn robust features
```

### Learning Rate Reduction

```python
ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5)
```

**Behavior:**
- Epoch 1-10: loss decreasing → learning_rate = 0.001
- Epoch 11-15: loss not improving → learning_rate = 0.0005
- Epoch 16-20: loss still stuck → learning_rate = 0.00025

**Why?** Helps model converge to better minimum

---

## Usage Guide

### Quick Start

```bash
# 1. Train the model (30 minutes)
Open: Next_Word_Prediction_Improved.ipynb
Run: All cells

# 2. Use predictor
Open: Predictions_Improved.ipynb
Run: Both cells
Type: "what a strenuous"
Output: "career"
```

### Example Prompts

**Good prompts (from training text):**
```
"what a strenuous"          → "career"
"at the dull"               → "weather"
"collection of textile"     → "samples"
"one morning when gregor"   → "samsa"
"getting up early all the"  → "time"
```

**Poor prompts (not in training data):**
```
"my name is"      → random (not in book)
"hello how are"   → random (not in book)
"what are you"    → random (not in book)
```

### Limitations

1. **Vocabulary Limited to Training Data**
   - Only knows words from "The Metamorphosis"
   - Out-of-vocabulary words → "Text not in vocabulary"

2. **Context Matters**
   - Trained on literary text, not conversational
   - Best with phrases similar to training data

3. **Deterministic Predictions**
   - Always picks highest probability word
   - No randomness/creativity

4. **Small Dataset**
   - ~1 book worth of text
   - Limited patterns to learn

---

## Troubleshooting

### "Missing nextword1.h5, tokenizer1.pkl"
**Solution:** Run the training notebook first

### "Text not in vocabulary"
**Cause:** Input contains words not in training data  
**Solution:** Use phrases from the book or retrain with more data

### Predictions seem random
**Cause:** Input doesn't match training patterns  
**Solution:** 
- Use in-vocabulary phrases
- Check if model finished training (200 epochs)
- Verify loss is decreasing

### Model predicting same word repeatedly
**Cause:** Overfitting or stuck in local minimum  
**Solution:**
- Add more dropout
- Reduce model size
- Get more training data

### Training loss not decreasing
**Possible causes:**
- Learning rate too high/low
- Model too small/large
- Need more epochs

**Solutions:**
- Adjust learning rate: `Adam(learning_rate=0.0005)`
- Try different batch sizes: `batch_size=16` or `64`
- Train longer: `epochs=300`

---

## Performance Metrics

### Original Model (1-word context)
- Context window: 1 word
- Sequences: ~8,000
- Training time: ~10 minutes
- Accuracy: Low (random-seeming predictions)

### Improved Model (5-word context)
- Context window: 5 words
- Sequences: ~8,000
- Training time: ~30 minutes
- Accuracy: Medium-High (coherent for in-vocabulary phrases)

---

## Future Improvements

1. **Larger Dataset**
   - Add more books/text
   - Increases vocabulary
   - Better pattern recognition

2. **Beam Search**
   - Generate top-K predictions instead of just top-1
   - Allow user to choose from options

3. **Temperature Sampling**
   ```python
   preds = np.random.choice(vocab_size, p=softmax(logits/temperature))
   ```
   - Add randomness for creative outputs

4. **Transfer Learning**
   - Use pre-trained embeddings (Word2Vec, GloVe)
   - Faster training, better generalization

5. **Transformer Architecture**
   - Replace LSTM with attention mechanisms
   - Better long-range dependencies

6. **Longer Context**
   - Increase from 5 to 10-20 words
   - Requires more memory and training time

---

## Conclusion

This next-word prediction system demonstrates core NLP and deep learning concepts:
- Text preprocessing and tokenization
- Sequence-to-sequence modeling
- LSTM neural networks
- Training and inference pipelines

The **improved 5-word context model** significantly outperforms the original 1-word model by capturing phrase-level patterns rather than isolated word transitions.

**Key Takeaway:** Context is critical in language modeling. More context → better predictions.

---

**Created:** January 2026  
**Model:** LSTM with 5-word context  
**Training Data:** The Metamorphosis by Franz Kafka  
**Framework:** TensorFlow/Keras
