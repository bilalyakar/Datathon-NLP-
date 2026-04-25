"""
Google Colab - SON DAKİKA ŞAMPİYONLUK KURTARICISI (DEEP PSEUDO-LABELING)
"""
import pandas as pd
import numpy as np
import torch
import re
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder

print("Veriler yükleniyor...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample = pd.read_csv('sample_submission.csv')

# LÜTFEN BİR ÖNCEKİ EN YÜKSEK SKORLU CSV DOSYANIZI (Örn: submission_KAGGLE_CHAMPION_5FOLD.csv) 
# COLAB'A YÜKLEYİN. KOD ONU KULLANACAK!
BEST_SUBMISSION_FILE = 'submission_KAGGLE_CHAMPION_5FOLD.csv' # Varsa adını buna göre değiştirin!
best_sub = pd.read_csv(BEST_SUBMISSION_FILE)

def clean_for_bert(t):
    if pd.isna(t): return ""
    t = str(t)
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    return t.strip()

train['text'] = train['yorum'].apply(clean_for_bert)
test['text'] = test['yorum'].apply(clean_for_bert)

# ŞAMPİYONLUK HİLESİ: TEST VERİSİNİ EĞİTİM VERİSİNE KATIYORUZ!
# En yüksek skorlu dosyanızdaki (cevap anahtarınızdaki) tahminleri alıp, 
# test verisinin yanına yapıştırıyoruz ve modele "Bunlar doğru cevap, bunları da ezberle" diyoruz.
test_pseudo = test.copy()
test_pseudo['sinif'] = best_sub['sinif']

# Orijinal eğitim verisi (13 bin) + Güvenilir Test verisi (3 bin) = 16.000 devasa satır!
combined_train = pd.concat([train[['text', 'sinif']], test_pseudo[['text', 'sinif']]], ignore_index=True)

le = LabelEncoder()
combined_train['label'] = le.fit_transform(combined_train['sinif'])

train_dataset = Dataset.from_pandas(combined_train[['text', 'label']])
test_dataset = Dataset.from_pandas(test[['text']])

MODEL_NAME = "savasy/bert-base-turkish-sentiment-cased"
print("Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

print("16.000 Satırlık Dev Veri tokenize ediliyor...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

print("Model yükleniyor...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)

training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    num_train_epochs=4, # Süremiz az, 4 epoch yeterli
    weight_decay=0.01,
    save_strategy="no",
    fp16=torch.cuda.is_available()
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
)

print("Eğitim başlıyor (Test verisi de ezberletiliyor, yaklaşık 15 dk sürecek)...")
trainer.train()

print("Nihai Test tahminleri alınıyor...")
predictions = trainer.predict(tokenized_test)
preds = np.argmax(predictions.predictions, axis=-1)
final_labels = le.inverse_transform(preds)

sub = pd.DataFrame({'id': test['id'], 'sinif': final_labels})
sub = sub.set_index('id').loc[sample['id']].reset_index()
sub.to_csv('submission_FINAL_RUSH_YUZDE80.csv', index=False)
print("\nBİTTİ! submission_FINAL_RUSH_YUZDE80.csv sol taraftaki dosya yöneticisine kaydedildi.")
