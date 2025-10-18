import pandas as pd                # Veri okuma ve işleme
import numpy as np                 # Matematiksel işlemler
import matplotlib.pyplot as plt    # Grafik çizme
from sklearn.model_selection import train_test_split  # Veriyi eğitim/test olarak ayırma
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv('student_performance.csv')

# Gelen ilk 5 satırı göster
print(data.head())

# veri temizleme işlemi yapılacak
print(f"🔧 Eksik değerler temizleniyor...")
df_clean = data.dropna(subset=['Study_Hours', 'Test_Score', 'Age', 'Attendance(%)'])
print(f"✅ Temiz veri: {len(df_clean)} öğrenci")

# Cinsiyet sütununu sayısal hale getirme (Male=1, Female=0)
df_clean['Gender_Numeric'] = (df_clean['Gender'] == 'Male').astype(int)


# ÇOK DEĞİŞKENLİ X VE Y AL
features = ['Age', 'Gender_Numeric', 'Study_Hours', 'Attendance(%)']
X = df_clean[features].values
y = df_clean['Test_Score'].values


# Veriyi eğitim ve test olarak bölmeye yarıyor
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

degrees = [1, 2, 3,4]
print(f"\n🔢 Çok değişkenli polinomsal regresyon modelleri oluşturuluyor...")

for degree in degrees:
    print(f"\n--- {degree}. DERECE POLİNOM ---")

    #polinom özellikleri oluşturma
    poly = PolynomialFeatures(degree=degree)
    x_train_poly = poly.fit_transform(x_train) #eğitim matrisi
    x_test_poly = poly.transform(x_test) #test matrisi

    #Model eğitimi
    model = LinearRegression() #Not:Polinom terimleri ile doğrusal olmayan ilişkileri öğrenebiliyor
    model.fit(x_train_poly, y_train)

    #Tahmin
    y_pred = model.predict(x_test_poly) #bu doğru mu emin değilim=test setindeki veriler için tahmin yapıyor

    #Performans değerlendirme
    r2 = r2_score(y_test, y_pred) #bu hesaplama modelin ne kadar iyi olduğunu gösteriyor
    print(f"R^2 Skoru: {r2:.4f}")
    mse = mean_squared_error(y_test, y_pred) #hata miktarını gösteriyor
    print(f"Ortalama Kare Hata (MSE): {mse:.4f}")
 # 🎨 Grafik oluştur
 
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, y_pred, color='purple', alpha=0.7, edgecolor='k')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.title(f'{degree}. Derece Polinomsal Regresyon\nR²={r2:.3f}, MSE={mse:.1f}')
    plt.xlabel('Gerçek Test Skoru')
    plt.ylabel('Tahmin Edilen Test Skoru')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()



##Burdan sonra diğer sonuçları görselleştirme kodları gelecek