# KREDİ KARTI DOLANDIRICILIK TESPİT SİSTEMİ - ARAYÜZÜ
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE

# XGBoost Kontrolü
try:
    import xgboost as xgb
except ImportError:
    st.error("XGBoost yüklü değil. Lütfen 'pip install xgboost' yapın.")

# SAYFA AYARLARI
st.set_page_config(
    page_title="Fraud Detection AI",
    page_icon="🛡️",
    layout="wide"
)

# FONKSİYONLAR

@st.cache_data # Veriyi her seferinde tekrar yüklemesin diye önbelleğe alıyoruz
def load_data():
    try:
        df = pd.read_csv('creditcard.csv')
        return df
    except FileNotFoundError:
        return None

@st.cache_data
def preprocess_data(df):
    # Time sütununu çıkar
    df = df.drop(['Time'], axis=1)
    # Amount ölçekleme
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    return df, scaler

# YAN MENÜ (SIDEBAR)
st.sidebar.title("🛡️ Kontrol Paneli")
st.sidebar.info("Kredi Kartı Dolandırıcılık Tespit Sistemi")
menu = ["Anasayfa & Veri", "Görselleştirme (EDA)", "Model Eğitimi & Performans", "Canlı Simülasyon"]
choice = st.sidebar.radio("Menü Seçimi", menu)

# VERİ YÜKLEME
df_raw = load_data()

if df_raw is None:
    st.error("HATA: 'creditcard.csv' dosyası bulunamadı! Lütfen dosyayı proje klasörüne ekleyin.")
    st.stop()

df, scaler = preprocess_data(df_raw.copy())
X = df.drop('Class', axis=1)
y = df['Class']

# ANASAYFA 
if choice == "Anasayfa & Veri":
    st.title("🏦 Kredi Kartı Dolandırıcılık Tespiti")
    st.markdown("""
    Bu proje, Makine Öğrenmesi algoritmaları kullanarak kredi kartı işlemlerinin 
    **Normal** mi yoksa **Dolandırıcılık (Fraud)** mı olduğunu tespit eder.
    
    **Kullanılan Teknolojiler:** Python, Scikit-Learn, XGBoost, Streamlit, SMOTE
    """)
    
    st.subheader("Veri Setine Genel Bakış")
    col1, col2, col3 = st.columns(3)
    col1.metric("Toplam İşlem", df.shape[0])
    col2.metric("Normal İşlem Sayısı", df['Class'].value_counts()[0])
    col3.metric("Dolandırıcılık Sayısı", df['Class'].value_counts()[1], delta_color="inverse")
    
    st.dataframe(df_raw.head(10))
    st.caption("Veri setindeki ilk 10 satır (Time sütunu dahil ham veri).")

# GÖRSELLEŞTİRME
elif choice == "Görselleştirme (EDA)":
    st.title("📊 Keşifsel Veri Analizi (EDA)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sınıf Dağılımı")
        fig1, ax1 = plt.subplots()
        df['Class'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax1, colors=['#66b3ff', '#ff9999'])
        ax1.set_ylabel('')
        st.pyplot(fig1)
        st.info("Veri seti son derece dengesiz (Imbalanced). Fraud oranı çok düşük.")

    with col2:
        st.subheader("İşlem Tutarı Dağılımı (Fraud vs Normal)")
        fig2, ax2 = plt.subplots()
        sns.histplot(df_raw[df_raw['Class']==1]['Amount'], bins=50, color='red', label='Fraud', kde=True, ax=ax2)
        sns.histplot(df_raw[df_raw['Class']==0]['Amount'], bins=50, color='blue', label='Normal', kde=True, ax=ax2)
        ax2.set_xlim(0, 2000) # Görünürlük için limiti kıstık
        ax2.legend()
        st.pyplot(fig2)

    st.subheader("Korelasyon Analizi")
    st.write("Dolandırıcılık (Class) ile en yüksek ilişkiye sahip özellikler:")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    corr = df.corr()
    cols = corr.nlargest(10, 'Class')['Class'].index
    cm = np.corrcoef(df[cols].values.T)
    sns.heatmap(cm, cbar=True, annot=True, square=True, fmt='.2f', yticklabels=cols.values, xticklabels=cols.values, cmap='coolwarm', ax=ax3)
    st.pyplot(fig3)

# MODEL EĞİTİMİ
elif choice == "Model Eğitimi & Performans":
    st.title("🤖 Model Eğitimi ve Karşılaştırma")
    
    st.write("Modelleri eğitmek için aşağıdaki butona basın. (SMOTE kullanılarak dengesiz veri sorunu çözülecektir).")
    
    # Parametre Seçimi
    model_secimi = st.multiselect("Hangi Modeller Eğitilsin?", 
                                  ["Logistic Regression", "Random Forest", "XGBoost"], 
                                  default=["Logistic Regression", "Random Forest"])
    
    if st.button("Modelleri Eğit ve Başlat"):
        if not model_secimi:
            st.warning("Lütfen en az bir model seçin!")
        else:
            with st.spinner('Veriler bölünüyor ve SMOTE uygulanıyor...'):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
                sm = SMOTE(random_state=42)
                X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
            
            st.success(f"Eğitim Seti Hazır! Normal/Fraud eşitlendi: {X_train_res.shape}")
            
            results = {}
            
            # İlerleme Çubuğu
            my_bar = st.progress(0)
            step = 100 // len(model_secimi)
            current_progress = 0

            for model_name in model_secimi:
                with st.spinner(f'{model_name} eğitiliyor...'):
                    if model_name == "Logistic Regression":
                        clf = LogisticRegression(max_iter=1000)
                    elif model_name == "Random Forest":
                        clf = RandomForestClassifier(n_estimators=50, random_state=42) # Hız için 50 yaptık
                    elif model_name == "XGBoost":
                        clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
                    
                    clf.fit(X_train_res, y_train_res)
                    y_pred = clf.predict(X_test)
                    y_prob = clf.predict_proba(X_test)[:, 1]
                    
                    roc_auc = auc(*roc_curve(y_test, y_prob)[:2])
                    ap_score = average_precision_score(y_test, y_prob)
                    
                    results[model_name] = {
                        "roc_auc": roc_auc,
                        "ap_score": ap_score,
                        "y_test": y_test,
                        "y_pred": y_pred,
                        "y_prob": y_prob
                    }
                    
                    current_progress += step
                    my_bar.progress(current_progress)
            
            my_bar.progress(100)
            st.success("Tüm modeller eğitildi!")
            
            # SONUÇLARI GÖSTER
            st.subheader("Sonuç Tablosu")
            res_df = pd.DataFrame(results).T[['roc_auc', 'ap_score']]
            res_df.columns = ['ROC-AUC Skoru', 'Precision-Recall Skoru']
            st.table(res_df.sort_values(by='Precision-Recall Skoru', ascending=False))
            
            # GRAFİKLER
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("ROC Eğrisi")
                fig_roc, ax_roc = plt.subplots()
                for name, res in results.items():
                    fpr, tpr, _ = roc_curve(res['y_test'], res['y_prob'])
                    ax_roc.plot(fpr, tpr, label=f'{name} (AUC={res["roc_auc"]:.2f})')
                ax_roc.plot([0, 1], [0, 1], 'k--')
                ax_roc.legend()
                ax_roc.set_title("ROC Curve")
                st.pyplot(fig_roc)

            with col2:
                st.subheader("Precision-Recall Eğrisi")
                fig_pr, ax_pr = plt.subplots()
                for name, res in results.items():
                    precision, recall, _ = precision_recall_curve(res['y_test'], res['y_prob'])
                    ax_pr.plot(recall, precision, label=f'{name} (AP={res["ap_score"]:.2f})')
                ax_pr.legend()
                ax_pr.set_title("Precision-Recall Curve")
                st.pyplot(fig_pr)

# SİMÜLASYON
elif choice == "Canlı Simülasyon":
    st.title("🕵️‍♂️ Dolandırıcılık Yakalama Simülasyonu")
    
    st.markdown("""
    Gerçek hayatta veriler (V1...V28) şifrelenmiş olduğu için elle giremeyiz. 
    Aşağıdaki butona basarak **Test Setinden rastgele bir işlem seçin** ve modelin bunu yakalayıp yakalayamadığını görün.
    """)
    
    # Modeli arkada hızlıca tekrar eğitiyoruz (veya st.session_state kullanılabilir ama basitlik için buraya ekliyoruz)
    # Gerçek uygulamada model kaydedilip (pickle) yüklenir.
    if 'model' not in st.session_state:
        st.warning("Önce 'Model Eğitimi' sekmesinden bir model eğitmelisiniz! (Demo için hızlı bir RF eğitiyoruz...)")
        with st.spinner("Demo Modeli Hazırlanıyor..."):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            sm = SMOTE(random_state=42)
            X_res, y_res = sm.fit_resample(X_train, y_train)
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X_res, y_res)
            st.session_state['model'] = model
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test
            st.success("Demo Modeli Hazır!")

    if st.button("Rastgele Bir İşlem Çek"):
        # Rastgele index
        import random
        idx = random.choice(st.session_state['X_test'].index)
        
        # İşlem bilgileri
        sample = st.session_state['X_test'].loc[idx]
        actual_class = st.session_state['y_test'].loc[idx]
        
        # Tahmin
        pred = st.session_state['model'].predict([sample])[0]
        prob = st.session_state['model'].predict_proba([sample])[0][1]
        
        st.write("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("İşlem Detayları")
            st.write(f"**Index ID:** {idx}")
            st.write(f"**İşlem Tutarı (Scaled):** {sample['Amount']:.4f}")
            st.write("**Diğer Değişkenler (V1..V28):** Gizli/Şifreli Banka Verisi")
            
        with col2:
            st.subheader("Yapay Zeka Analizi")
            if pred == 1:
                st.error(f"🚨 TAHMİN: DOLANDIRICILIK! (%{prob*100:.2f})")
            else:
                st.success(f"✅ TAHMİN: NORMAL İŞLEM (%{(1-prob)*100:.2f})")
            
            st.write("---")
            st.write(f"**GERÇEK DURUM:** {'🚨 FRAUD' if actual_class == 1 else '✅ NORMAL'}")
            
            if pred == actual_class:
                st.balloons()
                st.success("TEBRİKLER! Model doğru bildi.")
            else:
                st.warning("Model yanıldı.")