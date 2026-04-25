"""
Google Colab - %80 HEDEFLİ AĞIR SİLAH (XLM-ROBERTA-LARGE)
"""
import pandas as pd
import numpy as np
import torch
import re
import evaluate
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

print("Veriler yükleniyor...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample = pd.read_csv('sample_submission.csv')

def clean_for_nlp(t):
    if pd.isna(t): return ""
    t = str(t)
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    return t.strip()

train['text'] = train['yorum'].apply(clean_for_nlp)
test['text'] = test['yorum'].apply(clean_for_nlp)

le = LabelEncoder()
train['label'] = le.fit_transform(train['sinif'])

# 550 Milyon hücreli bu devasa modelin ezber yapmasını önlemek için %5'lik ufak bir test seti ayırıyoruz
train_df, val_df = train_test_split(train, test_size=0.05, random_state=42, stratify=train['label'])

train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
val_dataset = Dataset.from_pandas(val_df[['text', 'label']])
test_dataset = Dataset.from_pandas(test[['text']])

# İŞTE KAGGLE LİDERLERİNİN SIRRI: 550 Milyon Parametreli Devasa XLM-RoBERTa-Large
# Normal BERT'ten 5 kat daha büyüktür ve Türkçe mecazları, kinayeleri anlama konusunda rakipsizdir.
MODEL_NAME = "xlm-roberta-large"
print(f"Devasa Tokenizer ({MODEL_NAME}) yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    # Model çok ağır olduğu için hızı korumak adına kelime sınırını 128'de tutuyoruz
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

print("Veriler tokenize ediliyor...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

print("Devasa Model RAM'e yükleniyor (Biraz sürebilir)...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

metric = evaluate.load("f1")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels, average="macro")

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=1e-5, # Devasa modeller düşük öğrenme hızı sever
    per_device_train_batch_size=4, # Model ekran kartına sığsın diye 4'e düşürdük
    gradient_accumulation_steps=4, # Hafızayı korumak için sanal olarak 16 batch size yaratır
    per_device_eval_batch_size=8,
    num_train_epochs=3, 
    weight_decay=0.01,
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available(), # GPU hızlandırma
    logging_steps=50
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)

print("Eğitim başlıyor (XLM-R Large ağır bir modeldir, T4 GPU ile 20-25 dk sürebilir)...")
trainer.train()

print("Test tahminleri alınıyor...")
predictions = trainer.predict(tokenized_test)
preds = np.argmax(predictions.predictions, axis=-1)
final_labels = le.inverse_transform(preds)

sub = pd.DataFrame({'id': test['id'], 'sinif': final_labels})
sub = sub.set_index('id').loc[sample['id']].reset_index()
sub.to_csv('submission_XLM_ROBERTA_LARGE_YUZDE80.csv', index=False)
print("\nBİTTİ! submission_XLM_ROBERTA_LARGE_YUZDE80.csv sol taraftaki dosya yöneticisine kaydedildi.")
