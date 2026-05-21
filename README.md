# Natural Language Processing with Hugging Face Transformers

## Tugas Generative AI

---

# Name : RISHANDA FALIHA SAHLA - AI

# My Todo :

---

# 1. Example 1 - Sentiment Analysis

```python
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

classifier(
    "I am very excited to learn Natural Language Processing using Hugging Face Transformers."
)
```

## Result :

```python
[{'label': 'POSITIVE', 'score': 0.9987}]
```

## Analysis on example 1 :

The sentiment analysis model successfully classified the sentence as positive because it contains enthusiastic expressions about learning NLP.

---

# 2. Example 2 - Topic Classification

```python
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

classifier(
    "Artificial intelligence and machine learning are transforming modern technology.",
    candidate_labels=["technology", "sports", "health"]
)
```

## Analysis on example 2 :

The zero-shot classification model identified technology as the most relevant topic because the sentence discusses AI and machine learning.

---

# 3. Example 3 - Text Generation

```python
generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

generator(
    "Artificial intelligence can help humans by",
    max_length=40,
    num_return_sequences=2
)
```

## Analysis on example 3 :

The text generation model successfully generated sentence continuations based on the initial prompt.

---

# 3.5 Example - Masked Language Modeling

```python
unmasker = pipeline(
    "fill-mask",
    "distilroberta-base"
)

unmasker(
    "Machine learning can <mask> human productivity.",
    top_k=4
)
```

## Analysis on example 3.5 :

The model successfully predicted suitable words for the masked token based on sentence context.

---

# 4. Example 4 - Named Entity Recognition

```python
ner = pipeline(
    "ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english"
)

ner(
    "Elon Musk visited Jakarta and met President Joko Widodo in Indonesia."
)
```

## Analysis on example 4 :

The NER model successfully identified person names and locations from the sentence.

---

# 5. Example 5 - Question Answering

```python
qa_model = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

question = "Who invented the telephone?"

context = """
Alexander Graham Bell invented the telephone in 1876.
"""

qa_model(
    question=question,
    context=context
)
```

## Analysis on example 5 :

The question-answering model successfully extracted the correct answer from the provided context.

---

# 6. Example 6 - Text Summarization

```python
generator = pipeline(
    "text-generation",
    model="gpt2"
)

generator(
    "Technology has become an important part of human life in the digital era",
    max_length=50,
    num_return_sequences=1
)
```

## Analysis on example 6 :

The GPT-2 model generated a continuation text related to technology and modern life.

---

# 7. Example 7 - Translation Alternative

```python
translator = pipeline(
    "text-generation",
    model="gpt2"
)

translator(
    "Artificial intelligence will change the future of education and technology.",
    max_length=40,
    num_return_sequences=1
)
```

## Analysis on example 7 :

The model generated text continuation related to artificial intelligence and technology.

---

# Final Analysis

This project demonstrates several Natural Language Processing tasks using Hugging Face Transformers such as sentiment analysis, topic classification, text generation, masked language modeling, named entity recognition, and question answering.
