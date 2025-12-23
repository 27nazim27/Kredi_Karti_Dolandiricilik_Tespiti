import pandas as pd #veri okuma, düzenleme ve analiz işlemlerini yapmak
import numpy as np #sayısal hesaplamalar, diziler ve matematiksel işlemler yapmak
import matplotlib.pyplot as plt #grafikler ve görselleştirmeler oluşturmak
import seaborn as sns #Matplotlib üzerine kurulu, daha estetik ve istatistiksel grafikler çizmek
import time #zamanla ilgili işlemler yapmak, süre ölçmek

# Model ve Metrikler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score

# XGBoost Veriden tahmin yapmak, sınıflandırma yapmak ve karmaşık
# örüntüleri yakalamak için kullanılır.
try:
    import xgboost as xgb
except ImportError:
    print("XGBoost yüklü değil. 'pip install xgboost' komutunu çalıştırın.")
    exit()

# SMOTE
# Kullandığımız veri seti dengesiz bir veri seti olduğu için SMOTE kullandık
# SMOTE, dengesiz veri setlerinde azınlık sınıf için sentetik
# örnekler üreterek sınıf dağılımını dengeler
from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings("ignore")

# VERİ YÜKLEME VE ÖN ANALİZ
print("\n" + "="*60)
print("ADIM 1: Veri Yükleme ve Ön Analiz (EDA)")
print("="*60)

try:
    df = pd.read_csv('creditcard.csv')
    print(f"Veri Seti Yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
except FileNotFoundError:
    print("HATA: creditcard.csv bulunamadı.")
    exit()

# Sınıf Dağılımını Göster
fraud_count = df['Class'].value_counts()[1] #Class sütununda 1 (sahtekar) etiketine sahip kayıtların sayısını bulur.
normal_count = df['Class'].value_counts()[0] #Class sütununda 0 (normal) etiketine sahip kayıtların sayısını bulur.
fraud_ratio = fraud_count / len(df) * 100 #Sahtekar kayıtların, tüm veri setine oranını yüzde (%) olarak hesaplar.

print(f"Normal İşlem Sayısı: {normal_count}")
print(f"Dolandırıcılık Sayısı: {fraud_count}")
print(f"Dolandırıcılık Oranı: %{fraud_ratio:.3f}")

# GRAFİK 1: Sınıf Dağılımı ve Korelasyon
print("\n[GRAFİK AÇILIYOR]: Veri Analizi Grafikleri...")
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Pasta Grafiği
ax[0].pie([normal_count, fraud_count], labels=['Normal', 'Fraud'], autopct='%1.1f%%', colors=['#4CAF50', '#F44336'])
ax[0].set_title('İşlem Sınıfı Dağılımı (Dengesiz Veri)')

# Korelasyon Matrisi (Sadece Class ile en yüksek korelasyona sahip 10 özellik)
# Tüm tabloyu çizersek çok karışık olur, bu yüzden "Class" ile ilişkisine bakıyoruz.
corr = df.corr() #Veri setindeki tüm sayısal sütunlar arasındaki korelasyon matrisini hesaplar.
cols = corr.nlargest(10, 'Class')['Class'].index #Class değişkeniyle en yüksek korelasyona sahip 10 özelliğin adını seçer.
cm = np.corrcoef(df[cols].values.T) #Seçilen bu 10 özellik arasındaki korelasyon katsayılarını hesaplar.
sns.set(font_scale=1.0) #Seaborn grafiklerindeki yazı boyutunu ayarlar.
sns.heatmap(cm, cbar=True, annot=True, square=True, fmt='.2f', annot_kws={'size': 10}, 
            yticklabels=cols.values, xticklabels=cols.values, ax=ax[1], cmap='coolwarm')
#Özellikler arasındaki korelasyonu ısı haritası (heatmap) olarak görselleştirir.
ax[1].set_title('Class ile En Yüksek İlişkili 10 Özellik') #Grafiğe başlık ekler.
plt.tight_layout() #Grafik elemanlarının birbirine girmemesini sağlar.
plt.show()

# VERİ ÖN İŞLEME
print("\n" + "="*60)
print("ADIM 2: Veri Ön İşleme ve SMOTE (Dengeleme)")
print("="*60)

# Time sütununu çıkar, Amount sütununu ölçekle
df = df.drop(['Time'], axis=1)
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))

X = df.drop('Class', axis=1)
y = df['Class']

# Eğitim ve Test Ayrımı
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE Uygulama
print("SMOTE uygulanıyor (Bu işlem veriyi yapay olarak çoğaltır)...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print(f"Orijinal Eğitim Seti: {X_train.shape[0]} işlem")
print(f"SMOTE Sonrası Eğitim Seti: {X_train_res.shape[0]} işlem (Dengeli)")

# ÇOKLU MODEL EĞİTİMİ VE KARŞILAŞTIRMA
print("\n" + "="*60)
print("ADIM 3: Modellerin Yarıştırılması (Logistic Reg vs RF vs XGBoost)")
print("="*60)

# Modellerin tanımlanması
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, solver='lbfgs'),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

results = {}

for name, clf in classifiers.items():
    print(f"\nModel Eğitiliyor: {name}...")
    start_time = time.time()
    
    # Modeli Eğit
    clf.fit(X_train_res, y_train_res)
    
    # Tahmin Yap
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1] # Olasılık değerleri (ROC/PRC için)
    
    # Süre Hesapla
    elapsed_time = time.time() - start_time
    
    # Skorları Kaydet
    roc_auc =  auc(*roc_curve(y_test, y_prob)[:2])
    pr_auc = average_precision_score(y_test, y_prob)
    
    results[name] = {
        "model": clf,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "time": elapsed_time,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }
    
    print(f" -> Tamamlandı! Süre: {elapsed_time:.2f} sn | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

# SONUÇLARIN GÖRSELLEŞTİRİLMESİ
print("\n" + "="*60)
print("ADIM 4: Gelişmiş Sonuç Görselleştirmesi")
print("="*60)

# GRAFİK 2: Confusion Matrix Karşılaştırması
print("\n[GRAFİK AÇILIYOR]: Confusion Matrix Karşılaştırması...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
    axes[i].set_title(f"{name}\n(ROC: {res['roc_auc']:.3f})")
    axes[i].set_xlabel('Tahmin')
    axes[i].set_ylabel('Gerçek')

plt.tight_layout()
plt.show()

# GRAFİK 3: ROC ve Precision-Recall Eğrileri (En Profesyonel Grafik)
print("\n[GRAFİK AÇILIYOR]: Performans Eğrileri (ROC & Precision-Recall)...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# ROC Curve Çizimi
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax1.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {res["roc_auc"]:.3f})')

ax1.plot([0, 1], [0, 1], 'k--', lw=2)
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.set_title('ROC Eğrisi Karşılaştırması')
ax1.legend(loc="lower right")
ax1.grid(True, alpha=0.3)

# Precision-Recall Curve Çizimi (Dengesiz veri için ASIL önemli olan)
for name, res in results.items():
    precision, recall, _ = precision_recall_curve(y_test, res['y_prob'])
    ax2.plot(recall, precision, lw=2, label=f'{name} (AP = {res["pr_auc"]:.3f})')

ax2.set_xlabel('Recall (Yakalanan Dolandırıcılık Oranı)')
ax2.set_ylabel('Precision (Tahmin Doğruluğu)')
ax2.set_title('Precision-Recall Eğrisi (Dengesiz Veri İçin Kritik)')
ax2.legend(loc="lower left")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# --- 5. EN İYİ MODEL İÇİN FEATURE IMPORTANCE ---
# Genelde XGBoost veya RF en iyi sonucu verir. En iyi modele göre önem düzeylerini çizelim.
# Basitlik adına XGBoost'u alıyoruz (Genelde en iyisidir)
best_model_name = "XGBoost"
best_model = results[best_model_name]['model']

print(f"\n[GRAFİK AÇILIYOR]: {best_model_name} için Özellik Önem Düzeyleri...")
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(f"{best_model_name} - En Önemli 15 Değişken")
    plt.bar(range(15), importances[indices[:15]], align="center", color='teal')
    plt.xticks(range(15), X.columns[indices[:15]], rotation=45)
    plt.tight_layout()
    plt.show()

print("\nPROJE TAMAMLANDI!")
print("Raporunuzda şunlardan bahsetmeyi unutmayın:")
print("1. Neden Accuracy yerine Precision-Recall eğrisine odaklandınız?")
print("2. XGBoost'un Random Forest'a göre performans farkı nedir?")
print("3. SMOTE kullanmasaydık ne olurdu?")