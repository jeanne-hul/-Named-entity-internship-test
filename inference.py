from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline

# Use saved model
model_path = "NER_model"

# Mapping ID to lable
id2label = {
    0: "O",
    1: "B-MTN",
    2: "I-MTN"
}

#Lable to ID
label2id = {v: k for k, v in id2label.items()}

#Loading the model
model = AutoModelForTokenClassification.from_pretrained(
    model_path,
    id2label=id2label,
    label2id=label2id
)
#Loading the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

#print(model.config.id2label)
#print(model.config.label2id)

# Створення pipeline для NER
nlp = pipeline("ner", model=model, tokenizer=tokenizer)

# Test text
text = "Mount Everest is the highest mountain in the world."

# Tokenizing the input text
encoded_text = tokenizer(text)

# Testing
results = nlp(text)

# Вивести результати токенізації
print("tokens:", encoded_text['input_ids'])
print("tokenizer words:", tokenizer.convert_ids_to_tokens(encoded_text['input_ids']))

# Виведення результатів
print("Inference on new text:")
for entity in results:
    print(f"Token: {entity['word']} | Lable: {entity['entity']} | Confidence score: {entity['score']:.4f}")