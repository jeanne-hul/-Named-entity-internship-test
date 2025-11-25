from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments, BertTokenizerFast
from datasets import Dataset, DatasetDict
import json
import torch
from transformers import DataCollatorForTokenClassification

# Download JSON file
with open('mountain_ner.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

#  Check data structure
print(data[:2])  # Display first 2 records for visualisation

# Tokenizer BERT
tokenizer = BertTokenizerFast.from_pretrained("bert-base-cased")

# Mapping labels to numbers
label2id = {"O": 0, "B-MTN": 1, "I-MTN": 2}

# Function tokenisation and label alignment
def tokenize_and_align_labels(examples):
    # tokenisation sentence
    tokenized_inputs = tokenizer(examples["tokens"], truncation=True, padding=True, is_split_into_words=True)

    # label alignment with tokens
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(i)  # get ID for ewery words
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)  # set the special tokens to -100
            elif word_idx != previous_word_idx:
                label_ids.append(label2id[label[word_idx]]) # convert label to a number for first word in token
            else:
                label_ids.append(label2id[label[word_idx]])  #  convert label to a number for inside word

            previous_word_idx = word_idx
        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs

# Convert to Hugging Face Dataset
dataset = Dataset.from_list(data)
dataset = dataset.map(tokenize_and_align_labels, batched=True)
print(dataset[0])  # Display first records for visualisation

# Download BERT model for token classification
model = AutoModelForTokenClassification.from_pretrained(
    "bert-base-cased",
    num_labels=len(label2id),
    label2id=label2id
)

# Training parametrs
training_args = TrainingArguments(
    output_dir="./results",
    eval_steps=5,
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
)

# Initializing Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    eval_dataset=dataset,
    processing_class=tokenizer,
)

# Model training
trainer.train()

#Evaluating a model
results = trainer.evaluate()
print(results)

# Saving model and tokenizer
model.save_pretrained("./NER_model")
tokenizer.save_pretrained("./NER_model")

