"""
Google Colab için Türkçe BERT (V3 - %70+ SON VURUŞ)
"""
import pandas as pd
import numpy as np
import torch
import re
import evaluate
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder

print("Veriler yükleniyor...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample = pd.read_csv('sample_submission.csv')

def clean_for_bert(t):
    if pd.isna(t): return ""
    t = str(t)
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    return t.strip()

train['text'] = train['yorum'].apply(clean_for_bert)
test['text'] = test['yorum'].apply(clean_for_bert)

le = LabelEncoder()
train['label'] = le.fit_transform(train['sinif'])

# DİKKAT: Artık veriyi %90-%10 diye bölmüyoruz (Validation sildik)!
# Elimizdeki altından değerli 13.000 satırın %100'ünü modele veriyoruz ki maksimum kapasiteye çıksın.
train_dataset = Dataset.from_pandas(train[['text', 'label']])
test_dataset = Dataset.from_pandas(test[['text']])

MODEL_NAME = "savasy/bert-base-turkish-sentiment-cased"
print("Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    # max_length'i sınır olan 512'ye çıkardık! Model artık upuzun paragrafların sonunu bile okuyacak.
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

print("Veriler tokenize ediliyor (100% Eğitim Seti)...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

print("Model yükleniyor...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)

# Sadece eğitim yapacağımız için evaluation metriklerine gerek kalmadı.

training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=3e-5, 
    per_device_train_batch_size=8, # max_length 512 olduğu için RAM taşmasın diye 8'e düşürdük
    num_train_epochs=4, 
    weight_decay=0.05,
    label_smoothing_factor=0.1, # İŞTE YENİ SİLAH: Modelin ezberlemesini önleyip gerçek öğrenme sağlayan özellik!
    save_strategy="no", # Kaydetmekle vakit kaybetmeyip doğrudan eğitime odaklanıyoruz
    fp16=torch.cuda.is_available() 
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
)

print("Eğitim başlıyor (T4 GPU ile yaklaşık 15-18 dk)...")
trainer.train()

print("Test tahminleri alınıyor...")
predictions = trainer.predict(tokenized_test)
preds = np.argmax(predictions.predictions, axis=-1)
final_labels = le.inverse_transform(preds)

sub = pd.DataFrame({'id': test['id'], 'sinif': final_labels})
sub = sub.set_index('id').loc[sample['id']].reset_index()
sub.to_csv('submission_BERT_V3_YUZDE70.csv', index=False)
print("\nBİTTİ! submission_BERT_V3_YUZDE70.csv sol taraftaki dosya yöneticisine kaydedildi.")
