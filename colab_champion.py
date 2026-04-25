"""
Google Colab - %80 Hedefli 5-FOLD CV ŞAMPİYONLUK KODU
"""
import pandas as pd
import numpy as np
import torch
import re
import evaluate
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold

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

MODEL_NAME = "savasy/bert-base-turkish-sentiment-cased"
print("Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

test_dataset = Dataset.from_pandas(test[['text']])
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# LİDERLERİN SIRRI: 5-Fold Cross Validation
# Veriyi 5 parçaya bölüp, 5 AYRI model eğiteceğiz ve tahminlerinin ortalamasını alacağız!
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

test_preds = np.zeros((len(test), 3)) # 3 sınıf için olasılıkları toplayacağımız matris
metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels, average="macro")

print(f"\n--- {n_splits}-FOLD ÇAPRAZ DOĞRULAMA (KAGGLE ŞAMPİYONLUK YÖNTEMİ) BAŞLIYOR ---\n")

for fold, (train_idx, val_idx) in enumerate(skf.split(train['text'], train['label'])):
    print(f"\n=====================================")
    print(f"        FOLD {fold + 1} EĞİTİMİ BAŞLIYOR")
    print(f"=====================================")
    
    train_fold = train.iloc[train_idx]
    val_fold = train.iloc[val_idx]
    
    train_ds = Dataset.from_pandas(train_fold[['text', 'label']])
    val_ds = Dataset.from_pandas(val_fold[['text', 'label']])
    
    tok_train = train_ds.map(tokenize_function, batched=True)
    tok_val = val_ds.map(tokenize_function, batched=True)
    
    # Her fold için modeli sıfırlıyoruz!
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)
    
    training_args = TrainingArguments(
        output_dir=f"./results_fold_{fold}",
        eval_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3, # Her fold 3 tur eğitilecek
        weight_decay=0.01,
        save_strategy="epoch",
        load_best_model_at_end=True, # En iyi epoch'u otomatik seçer
        fp16=torch.cuda.is_available(),
        logging_steps=100
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_train,
        eval_dataset=tok_val,
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    
    print(f"Fold {fold+1} için Test Verisi Tahminleri Alınıyor...")
    preds = trainer.predict(tokenized_test)
    
    # Softmax ile olasılıkları hesapla ve test_preds matrisine ekle
    probs = torch.nn.functional.softmax(torch.tensor(preds.predictions), dim=-1).numpy()
    test_preds += probs / n_splits # Ortalamasını alarak ekliyoruz!

print("\nTÜM FOLD'LAR BİTTİ! KESİN KARAR VERİLİYOR...")
# 5 Modelin ortalama olasılıklarına göre nihai karar:
final_preds_encoded = np.argmax(test_preds, axis=1)
final_labels = le.inverse_transform(final_preds_encoded)

sub = pd.DataFrame({'id': test['id'], 'sinif': final_labels})
sub = sub.set_index('id').loc[sample['id']].reset_index()
sub.to_csv('submission_KAGGLE_CHAMPION_5FOLD.csv', index=False)
print("\nBİTTİ! submission_KAGGLE_CHAMPION_5FOLD.csv kaydedildi.")
