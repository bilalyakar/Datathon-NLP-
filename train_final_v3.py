"""
TEKNOFEST 2026 DATATHON - %70+ V9 (Pseudo-Labeling / Yarı Denetimli Öğrenme)
"""
import sys
import traceback

def main():
    import pandas as pd, numpy as np, re, time, warnings, os
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifierCV
    from sklearn.svm import LinearSVC
    from sklearn.naive_bayes import ComplementNB, MultinomialNB
    from sklearn.ensemble import StackingClassifier
    from sklearn.preprocessing import LabelEncoder
    from scipy.sparse import hstack, csr_matrix, vstack

    sys.stdout.reconfigure(encoding='utf-8')
    warnings.filterwarnings('ignore')
    def p(msg): print(msg, flush=True)

    t0 = time.time()
    p("\n" + "="*65)
    p("  TEKNOFEST 2026 - DUYGU ANALİZİ (V9 - PSEUDO LABELING)")
    p("="*65)

    BASE_DIR = r"c:\Users\topya\Desktop\DATATHON"
    train = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'))
    test  = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'))
    sample= pd.read_csv(os.path.join(BASE_DIR, 'sample_submission.csv'))

    p("\n[1/6] Gizli Yapısal Özellikler Çıkarılıyor...")
    
    def extract_features(df):
        features = []
        for text in df['yorum']:
            if pd.isna(text): 
                features.append([0.0, 0.0, 0.0])
                continue
            text_str = str(text)
            text_len = max(len(text_str), 1)
            words = text_str.split()
            word_count = max(len(words), 1)
            
            exc_ratio = text_str.count('!') / text_len
            q_ratio = text_str.count('?') / text_len
            upper_ratio = sum(1 for w in words if w.isupper() and len(w) > 1) / word_count
            
            features.append([exc_ratio, q_ratio, upper_ratio])
        return csr_matrix(np.array(features))

    X_tr_meta = extract_features(train)
    X_te_meta = extract_features(test)

    p("\n[2/6] Hassas Metin Standartlaştırma...")
    poz_e = set('\U0001F44D\U0001F60D\U0001F60A\u2764\U0001F496\U0001F525\u2728\U0001F44C\U0001F64F\U0001F31F\U0001F973\U0001F929\U0001F618')
    neg_e = set('\U0001F44E\U0001F622\U0001F620\U0001F621\U0001F494\U0001F92C\U0001F92E\U0001F614\U0001F61E\U0001F641\U0001F62D')

    def god_clean(text):
        if pd.isna(text): return ""
        t = str(text)
        pe = sum(1 for c in t if c in poz_e)
        ne = sum(1 for c in t if c in neg_e)
        
        t = t.lower()
        t = re.sub(r'https?://\S+|www\.\S+', '', t) 
        t = re.sub(r'[^a-zçğıöşü\s]', ' ', t)
        
        if pe > 0: t += ' süperemoji ' * min(pe, 3)
        if ne > 0: t += ' berbatemoji ' * min(ne, 3)
        
        return re.sub(r'\s+', ' ', t).strip()

    train['clean'] = train['yorum'].apply(god_clean)
    test['clean'] = test['yorum'].apply(god_clean)

    p("\n[3/6] NLP Özellik Uzayı (180.000 Özellik)...")
    word_vec = TfidfVectorizer(max_features=60000, ngram_range=(1, 4), min_df=2, sublinear_tf=True)
    char_vec = TfidfVectorizer(max_features=120000, analyzer='char', ngram_range=(2, 6), min_df=2, sublinear_tf=True)

    X_tr_w = word_vec.fit_transform(train['clean'])
    X_te_w = word_vec.transform(test['clean'])
    X_tr_c = char_vec.fit_transform(train['clean'])
    X_te_c = char_vec.transform(test['clean'])

    X_tr = hstack([X_tr_w, X_tr_c, X_tr_meta]).tocsr()
    X_te = hstack([X_te_w, X_te_c, X_te_meta]).tocsr()

    le = LabelEncoder()
    y = le.fit_transform(train['sinif'])

    p("\n[4/6] 1. Aşama Eğitim (God Mode Stacking - ~4 dakika sürebilir)...")
    
    estimators = [
        ('svc_1', LinearSVC(C=0.4, max_iter=3000, random_state=42, class_weight='balanced')),
        ('svc_2', LinearSVC(C=1.0, max_iter=3000, random_state=42)),
        ('lr_1', LogisticRegression(C=2.0, max_iter=3000, solver='lbfgs', random_state=42, class_weight='balanced')),
        ('lr_2', LogisticRegression(C=5.0, max_iter=3000, solver='lbfgs', random_state=42)),
        ('nb_comp', ComplementNB(alpha=0.1)),
        ('nb_mult', MultinomialNB(alpha=0.05)),
        ('sgd_1', SGDClassifier(loss='modified_huber', penalty='l2', max_iter=3000, random_state=42, class_weight='balanced')),
        ('sgd_2', SGDClassifier(loss='log_loss', penalty='elasticnet', max_iter=3000, random_state=42))
    ]
    
    meta_model = RidgeClassifierCV(alphas=[0.1, 1.0, 10.0], cv=5)
    
    # predict_proba kullanabilmek için stack_method='predict_proba' 
    # Ancak LinearSVC predict_proba desteklemediği için karar fonksiyonu kullanır.
    stacker = StackingClassifier(estimators=estimators, final_estimator=meta_model, cv=5, n_jobs=1, passthrough=False)
    
    stacker.fit(X_tr, y)

    p("\n[5/6] Pseudo-Labeling (Yarı Denetimli Öğrenme) Uygulanıyor...")
    # Test verisini tahmin et
    test_decision = stacker.decision_function(X_te)
    
    # Karar fonksiyonunu olasılıklara dönüştürmek için softmax benzeri bir işlem (veya sadece max değeri kullanma)
    # RidgeClassifierCV predict_proba desteklemez, decision_function verir. Güven skorunu mutlak değer ile ölçeceğiz.
    confidence_scores = np.max(np.abs(test_decision), axis=1)
    
    # En yüksek güvene sahip %15'lik test verisini seç
    threshold = np.percentile(confidence_scores, 85)
    confident_mask = confidence_scores > threshold
    
    num_pseudo = confident_mask.sum()
    p(f"  -> En yüksek güven skoruna sahip {num_pseudo} test verisi bulundu ve EĞİTİM SETİNE EKLENİYOR!")
    
    if num_pseudo > 0:
        X_pseudo = X_te[confident_mask]
        y_pseudo = stacker.predict(X_te)[confident_mask]
        
        # Orijinal eğitim seti ile yüksek güvenli test verisini birleştir
        X_tr_expanded = vstack([X_tr, X_pseudo])
        y_expanded = np.concatenate([y, y_pseudo])
        
        p("\n[6/6] 2. Aşama: Model Genişletilmiş Veriyle Tekrar Eğitiliyor (Son düzlük, ~4 dakika)...")
        # Yeni ve daha büyük veriyle modeli sıfırdan son kez eğit!
        stacker.fit(X_tr_expanded, y_expanded)
        
        final_pred_encoded = stacker.predict(X_te)
    else:
        final_pred_encoded = stacker.predict(X_te)

    final_pred = le.inverse_transform(final_pred_encoded)

    sub = pd.DataFrame({'id': test['id'], 'sinif': final_pred})
    sub = sub.set_index('id').loc[sample['id']].reset_index()
    sub.to_csv(os.path.join(BASE_DIR, 'submission_v9_PSEUDO.csv'), index=False)

    p(f"\n  BİTTİ! ({time.time()-t0:.0f}s) 'submission_v9_PSEUDO.csv' MASAÜSTÜNÜZDE HAZIR.")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("\n!!! HATA OLUŞTU !!!")
        print(traceback.format_exc())
        with open(r'c:\Users\topya\Desktop\DATATHON\hata_logu.txt', 'w', encoding='utf-8') as f:
            f.write(traceback.format_exc())
    finally:
        input("\nÇıkmak için ENTER tuşuna basın...")
