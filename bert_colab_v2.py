"""
Google Colab için Türkçe BERT (V2 - %70+ Kesin Hedefli)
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

def clean_for_bert(t):
    if pd.isna(t): return ""
    t = str(t)
    # Sadece linkleri siliyoruz, geri kalan her şey (büyük/küçük harf, noktalama) model için önemli!
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    return t.strip()

train['text'] = train['yorum'].apply(clean_for_bert)
test['text'] = test['yorum'].apply(clean_for_bert)

le = LabelEncoder()
train['label'] = le.fit_transform(train['sinif'])

train_df, val_df = train_test_split(train, test_size=0.1, random_state=42, stratify=train['label'])

train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
val_dataset = Dataset.from_pandas(val_df[['text', 'label']])
test_dataset = Dataset.from_pandas(test[['text']])

# SIRRIMIZ BURADA: Sıfırdan bir model yerine, halihazırda duygu analizi için eğitilmiş 
# en iyi Türkçe modellerden birini (savasy) alıp, kendi verimize göre ince ayar yapıyoruz!
MODEL_NAME = "savasy/bert-base-turkish-sentiment-cased"
print("Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    # max_length'i 128'den 256'ya çıkardık. Çünkü uzun ve öfkeli yorumlar 128 kelimeden sonra kesiliyordu.
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

print("Veriler tokenize ediliyor...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

print("Model yükleniyor...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)

metric = evaluate.load("f1")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels, average="macro")

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=3e-5, # Biraz daha hızlı öğrenmesi için artırdık
    per_device_train_batch_size=16, # Hafıza (RAM) taşmasın diye batch_size küçültüldü
    per_device_eval_batch_size=16,
    num_train_epochs=4, # 3 yerine 4 tur eğitiyoruz
    weight_decay=0.05,
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available() 
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)

print("Eğitim başlıyor (T4 GPU ile yaklaşık 12-15 dk)...")
trainer.train()

print("Test tahminleri alınıyor...")
predictions = trainer.predict(tokenized_test)
preds = np.argmax(predictions.predictions, axis=-1)
final_labels = le.inverse_transform(preds)

sub = pd.DataFrame({'id': test['id'], 'sinif': final_labels})
sub = sub.set_index('id').loc[sample['id']].reset_index()
sub.to_csv('submission_BERT_V2_FINAL.csv', index=False)
print("\nBİTTİ! submission_BERT_V2_FINAL.csv sol taraftaki dosya yöneticisine kaydedildi.")
