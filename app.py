# ============================================
# Poetry Generation using Simple RNN (One-to-Many)
# ============================================

import os
import pickle
import numpy as np
import streamlit as st

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# ============================================
# Configuration
# ============================================

DATASET = "tiny-shakespeare.txt"

MODEL = "poetry_model.keras"

TOKENIZER_FILE = "tokenizer.pkl"

MAX_WORDS = 5000

SEQ_LEN = 10

# ============================================
# Train Model
# ============================================

def train_model():

    print("Training Poetry Generator...")

    with open(DATASET, "r", encoding="utf-8") as f:
        text = f.read().lower()

    print("Dataset Length :", len(text))

    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts([text])

    total_words = min(
        MAX_WORDS,
        len(tokenizer.word_index) + 1
    )

    sequences = []

    words = text.split()

    for i in range(SEQ_LEN, len(words)):

        seq = words[i-SEQ_LEN:i+1]

        encoded = tokenizer.texts_to_sequences(
            [" ".join(seq)]
        )[0]

        if len(encoded) == SEQ_LEN + 1:
            sequences.append(encoded)

    sequences = np.array(sequences)

    print("Sequences :", sequences.shape)

    X = sequences[:, :-1]

    y = sequences[:, -1]


    with open(TOKENIZER_FILE, "wb") as f:
        pickle.dump(tokenizer, f)
            # ============================================
    # Build Simple RNN Model
    # ============================================

    model = Sequential()

    model.add(
        Embedding(
            input_dim=total_words,
            output_dim=128,
            input_length=SEQ_LEN
        )
    )

    model.add(
        SimpleRNN(
            128,
            activation="tanh"
        )
    )

    model.add(
        Dense(
            128,
            activation="relu"
        )
    )

    model.add(
        Dense(
            total_words,
            activation="softmax"
        )
    )

    model.summary()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Training...")

    model.fit(
        X,
        y,
        epochs=20,
        batch_size=128
    )

    model.save(MODEL)

    print("Model Saved Successfully!")
    # ============================================
# Generate Poetry
# ============================================

def generate_poetry(seed_text, next_words=20):

    model = load_model(MODEL)

    with open(TOKENIZER_FILE, "rb") as f:
        tokenizer = pickle.load(f)

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences(
            [seed_text]
        )[0]

        token_list = pad_sequences(
            [token_list],
            maxlen=SEQ_LEN,
            padding="pre"
        )

        predicted = np.argmax(
            model.predict(token_list, verbose=0),
            axis=-1
        )[0]

        output_word = ""

        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break

        if output_word == "":
            break

        seed_text += " " + output_word

    return seed_text


# ============================================
# Train if Model Doesn't Exist
# ============================================

if not os.path.exists(MODEL):
    train_model()


# ============================================
# Streamlit UI
# ============================================

st.title("📖 Poetry Generation using Simple RNN")

st.write("One-to-Many RNN Example")

seed = st.text_input(
    "Enter starting word or phrase",
    "love"
)

num_words = st.slider(
    "Number of words to generate",
    10,
    100,
    30
)

if st.button("Generate Poetry"):

    result = generate_poetry(
        seed,
        num_words
    )

    st.subheader("Generated Text")

    st.write(result)