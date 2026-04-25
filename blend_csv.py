import pandas as pd
import os

BASE_DIR = r"c:\Users\topya\Desktop\DATATHON"

# LÜTFEN ELİNİZDEKİ EN İYİ SKOR ALAN 3 DOSYANIN ADINI BURAYA YAZIN
# (Örnek olarak şu ana kadarki en iyileri yazdım, eğer klasörünüzde isimleri farklıysa güncelleyin)
best_files = [
    'submission_BERT_V2_FINAL.csv',   # %68.565 alan dosyanız
    'submission_BERT_SAMPİYON.csv',   # %68.438 alan dosyanız
    'submission_ELECTRA_FINAL.csv'    # Yeni Colab kodundan gelecek olan ELECTRA dosyanız
]

print("Dosyalar okunuyor ve Yapay Zeka Konseyi (Çoğunluk Oyu) kuruluyor...\n")

dfs = []
for file in best_files:
    path = os.path.join(BASE_DIR, file)
    if os.path.exists(path):
        dfs.append(pd.read_csv(path))
        print(f"BAŞARILI: {file} oylamaya katıldı.")
    else:
        print(f"HATA: {file} klasörde bulunamadı! İsimlerini kontrol edin.")

if len(dfs) < 3:
    print("\nUYARI: Çoğunluk oylaması yapabilmek için (eşitlik bozulması için) en az 3 adet dosyaya (TEK SAYI) ihtiyacımız var!")
else:
    # İd'leri al
    merged = dfs[0][['id']].copy()
    
    # Tüm modellerin oylarını yan yana diz
    for i, df in enumerate(dfs):
        merged[f'oy_{i}'] = df['sinif']
        
    # Her satır için en çok tekrar eden (çoğunluğun dediği) sınıfı bul
    oylar = merged[[f'oy_{i}' for i in range(len(dfs))]]
    merged['final_sinif'] = oylar.mode(axis=1)[0]
    
    sub = pd.DataFrame({'id': merged['id'], 'sinif': merged['final_sinif']})
    output_path = os.path.join(BASE_DIR, 'submission_ENSEMBLE_FINAL.csv')
    sub.to_csv(output_path, index=False)
    
    print(f"\nBİTTİ! Farklı yapay zekaların zayıf yönleri birbirini kapattı.")
    print(f"Nihai dosyanız oluşturuldu: {output_path}")

input("\nÇıkmak için ENTER tuşuna basın...")
