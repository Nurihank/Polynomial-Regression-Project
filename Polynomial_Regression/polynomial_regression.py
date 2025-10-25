import pandas as pd                # Veri okuma ve işleme
import numpy as np                 # Matematiksel işlemler
import matplotlib.pyplot as plt    # Grafik çizme
from sklearn.model_selection import train_test_split  # Veriyi eğitim/test olarak ayırma
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os                          # Klasör oluşturma için
from datetime import datetime      # Zaman damgası için

data = pd.read_csv('data/student_performance.csv')

# Gelen ilk 5 satırı göster
print(data.head())

# veri temizleme işlemi yapılacak
print(f"🔧 Eksik değerler temizleniyor...")
df_clean = data.dropna(subset=['Study_Hours', 'Test_Score', 'Age', 'Attendance(%)'])
print(f"✅ Temiz veri: {len(df_clean)} öğrenci")

# 3 BAĞIMSIZ DEĞİŞKEN İLE X VE Y AL (cinsiyet kaldırıldı)
features = ['Age', 'Study_Hours', 'Attendance(%)']
X = df_clean[features].values #Bağımsız değişkenler (3 özellik)
y = df_clean['Test_Score'].values #Bağımlı değişken

#optimized parametreler= 0.05 ,12345
test_size = 0.05    
random_state = 12345   


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

# GÖRSEL KAYDETME İÇİN KLASÖR OLUŞTUR
output_main_folder = "output"
if not os.path.exists(output_main_folder):
    os.makedirs(output_main_folder)

output_folder = os.path.join(output_main_folder, f"test_size={test_size}_random_state={random_state}")
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"KLASOR: Optimize edilmiş çıktı klasörü oluşturuldu: {output_folder}")
else:
    print(f"KLASOR: Mevcut optimize edilmiş klasör kullanılıyor: {output_folder}")

# Matplotlib ayarları - ekran görünümü için küçük, kayıt için yüksek kalite
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.format'] = 'png'
plt.rcParams['savefig.bbox'] = 'tight'

degrees = [1, 2, 3, 4, 5, 6]
print(f"\n🔢 3 değişkenli polinomsal regresyon modelleri oluşturuluyor (1-6. derece)...")

# Modelleri sakla
models = []
r2_scores = []
mse_scores = []

# Tüm modelleri eğit
for i, degree in enumerate(degrees):
    print(f"\n--- {degree}. DERECE POLİNOM ---")

    #polinom özellikleri oluşturma
    poly = PolynomialFeatures(degree=degree)
    x_train_poly = poly.fit_transform(x_train)
    x_test_poly = poly.transform(x_test)

    #Model eğitimi
    model = LinearRegression()
    model.fit(x_train_poly, y_train)

    #Tahmin - Hem eğitim hem test için
    y_train_pred = model.predict(x_train_poly)
    y_test_pred = model.predict(x_test_poly)

    #Performans değerlendirme - Hem eğitim hem test
    train_r2 = r2_score(y_train, y_train_pred) #eğitim verisine performansı
    test_r2 = r2_score(y_test, y_test_pred) #test verisine performansı
    train_mse = mean_squared_error(y_train, y_train_pred) #eğitim verisine MSE
    test_mse = mean_squared_error(y_test, y_test_pred) #test verisine MSE
    
    print(f"EĞİTİM R² Skoru: {train_r2:.4f}")
    print(f"TEST R² Skoru: {test_r2:.4f}")
    print(f"EĞİTİM MSE: {train_mse:.4f}")
    print(f"TEST MSE: {test_mse:.4f}")
    
    # OVERFITTING ANALİZİ - RENK KODLAMALI
    r2_diff = train_r2 - test_r2
    mse_diff = test_mse - train_mse
    
    print(f"📊 R² Farkı (Eğitim-Test): {r2_diff:.4f}")
    print(f"📊 MSE Farkı (Test-Eğitim): {mse_diff:.4f}")
    
    if r2_diff > 0.1:
        print("\033[91m🚨 CİDDİ OVERFİTTİNG TESPİT EDİLDİ! (R² farkı > 0.1)\033[0m")  # Kırmızı
    elif r2_diff > 0.05:
        print("\033[93m⚠️ HAFİF OVERFİTTİNG RİSKİ VAR (R² farkı > 0.05)\033[0m")  # Sarı
    else:
        print("\033[92m✅ Overfitting sorunu yok\033[0m")  # Yeşil
    
    # Sonuçları sakla (artık hem eğitim hem test)
    models.append((poly, model))
    r2_scores.append((train_r2, test_r2))
    mse_scores.append((train_mse, test_mse))

print("\n" + "="*60)
print("🎯 TÜM GRAFİKLER AYRI PENCEREDE AÇILIYOR...")
print("="*60)

# 1. PENCERE: Model Performansı (2x3 grid - 6 grafik için)
print("\n📊 1. PENCERE: Model Performansı")
fig1, axes1 = plt.subplots(2, 3, figsize=(12, 8))  # Küçültüldü
fig1.suptitle('Model Performansı: Gerçek vs Tahmin (1-6. Derece)', fontsize=14, fontweight='bold')

for i, degree in enumerate(degrees):
    poly, model = models[i]
    
    # Test tahminleri
    x_test_poly = poly.transform(x_test)
    y_pred = model.predict(x_test_poly)
    
    row, col = i // 3, i % 3
    ax = axes1[row, col]
    
    ax.scatter(y_test, y_pred, color='purple', alpha=0.7, edgecolor='k', s=60, 
               label='Gerçek vs Tahmin Değerleri')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2, 
            label='Mükemmel Tahmin Çizgisi (y=x)')
    ax.set_title(f'{degree}. Derece Polinom\nTest R²={r2_scores[i][1]:.3f}, Train R²={r2_scores[i][0]:.3f}', fontsize=10)
    ax.set_xlabel('Gerçek Test Skoru')
    ax.set_ylabel('Tahmin Edilen Test Skoru')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(fontsize=8, loc='upper left')

plt.tight_layout()

# 1. PENCERE GÖRSELI KAYDET
image_path = os.path.join(output_folder, "01_Model_Performansi_Gercek_vs_Tahmin.png")
plt.savefig(image_path, dpi=300, bbox_inches='tight')
print(f"💾 1. Pencere kaydedildi: {image_path}")

plt.show()

print("\n" + "="*60)
print("🎯 2. PENCERE: OVERFITTING ANALİZİ")
print("="*60)

# OVERFITTING ANALİZ GRAFİĞİ
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))  # Küçültüldü
fig2.suptitle('Overfitting Analizi: Eğitim vs Test Performansı', fontsize=14, fontweight='bold')

# Sol grafik: R² skorları
degrees_list = degrees
train_r2_list = [r2_scores[i][0] for i in range(len(degrees))]
test_r2_list = [r2_scores[i][1] for i in range(len(degrees))]

ax1.plot(degrees_list, train_r2_list, 'o-', color='blue', linewidth=2, markersize=8, label='Eğitim R²')
ax1.plot(degrees_list, test_r2_list, 'o-', color='red', linewidth=2, markersize=8, label='Test R²')
ax1.fill_between(degrees_list, train_r2_list, test_r2_list, alpha=0.2, color='yellow', label='Overfitting Alanı')

ax1.set_title('R² Skoru: Eğitim vs Test', fontsize=10)
ax1.set_xlabel('Polinom Derecesi', fontsize=9)
ax1.set_ylabel('R² Skoru', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xticks(degrees_list)

# Sağ grafik: MSE skorları
train_mse_list = [mse_scores[i][0] for i in range(len(degrees))]
test_mse_list = [mse_scores[i][1] for i in range(len(degrees))]

ax2.plot(degrees_list, train_mse_list, 'o-', color='blue', linewidth=2, markersize=8, label='Eğitim MSE')
ax2.plot(degrees_list, test_mse_list, 'o-', color='red', linewidth=2, markersize=8, label='Test MSE')
ax2.fill_between(degrees_list, test_mse_list, train_mse_list, alpha=0.2, color='orange', label='Overfitting Alanı')

ax2.set_title('MSE: Eğitim vs Test', fontsize=10)
ax2.set_xlabel('Polinom Derecesi', fontsize=9)
ax2.set_ylabel('Ortalama Kare Hata (MSE)', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.set_xticks(degrees_list)

plt.tight_layout()

# 2. PENCERE GÖRSELI KAYDET
image_path = os.path.join(output_folder, "02_Overfitting_Analizi_Egitim_vs_Test.png")
plt.savefig(image_path, dpi=300, bbox_inches='tight')
print(f"💾 2. Pencere kaydedildi: {image_path}")

plt.show()

# DETAYLI OVERFITTING ANALİZ TABLOSU
print("\n📊 DETAYLI OVERFITTING ANALİZ TABLOSU:")
print("="*90)
print(f"{'Derece':<7} {'Train R²':<9} {'Test R²':<9} {'R² Fark':<9} {'Train MSE':<10} {'Test MSE':<10} {'MSE Fark':<10} {'Durum':<15}")
print("-"*90)

best_degree = 1
best_test_r2 = 0
overfitting_count = 0

for i, degree in enumerate(degrees):
    train_r2 = r2_scores[i][0]
    test_r2 = r2_scores[i][1]
    train_mse = mse_scores[i][0]
    test_mse = mse_scores[i][1]
    r2_diff = train_r2 - test_r2
    mse_diff = test_mse - train_mse
    
    # En iyi test performansını bul
    if test_r2 > best_test_r2:
        best_test_r2 = test_r2
        best_degree = degree
    
    # Overfitting durumu belirle
    if r2_diff > 0.1:
        status = "🚨 Ciddi OF"
        overfitting_count += 1
    elif r2_diff > 0.05:
        status = "⚠️ Hafif Risk"
    else:
        status = "✅ İyi"
    
    print(f"{degree:<7} {train_r2:<9.3f} {test_r2:<9.3f} {r2_diff:<9.3f} {train_mse:<10.1f} {test_mse:<10.1f} {mse_diff:<10.1f} {status:<15}")

# ÖNERİLER VE SONUÇLAR
print("\n" + "="*90)
print("📈 OVERFITTING ANALİZ SONUÇLARI:")
print("-"*50)
print(f"🏆 En İyi Test Performansı: {best_degree}. derece (Test R² = {best_test_r2:.3f})")
print(f"⚠️ Overfitting Tespit Edilen Dereceler: {overfitting_count} adet")

# Overfitting başlama noktasını bul
overfitting_start = None
for i, degree in enumerate(degrees):
    r2_diff = r2_scores[i][0] - r2_scores[i][1]
    if r2_diff > 0.05:
        overfitting_start = degree
        break

if overfitting_start:
    print(f"📊 Overfitting Başlama Noktası: {overfitting_start}. derece")
else:
    print("📊 Overfitting Tespit Edilmedi")

# Model karmaşıklık analizi
feature_counts = []
for i, degree in enumerate(degrees):
    poly = models[i][0]
    feature_count = poly.n_output_features_
    feature_counts.append(feature_count)
    
print(f"\n🔢 MODEL KARMAŞIKLIK ANALİZİ:")
print("-"*40)
for i, degree in enumerate(degrees):
    print(f"{degree}. derece: {feature_counts[i]} özellik")

# ÖNERİ
print(f"\n💡 ÖNERİ:")
print(f"   • En güvenli seçim: {best_degree}. derece polinom")
print(f"   • En yüksek test performansı: {best_test_r2:.3f}")
if overfitting_start and overfitting_start <= best_degree + 1:
    print(f"   • {overfitting_start}. dereceden sonra overfitting riski artıyor")
print("="*90)

# Study_Hours ve Attendance(%) için grid oluştur
study_hours_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)  # Study_Hours
attendance_range = np.linspace(X[:, 2].min(), X[:, 2].max(), 30)   # Attendance(%)
Study_grid, Attendance_grid = np.meshgrid(study_hours_range, attendance_range)


print("\n" + "="*60)
print("🎯 3. PENCERE: 4D Polinom Regresyon (1-6. Derece, Yaş + Study Hours + Attendance + Test Score)")
print("="*60)
for i, degree in enumerate(degrees):
    poly, model = models[i]
    
    # Her derece için YENİ bir figür oluştur
    fig = plt.figure(figsize=(8, 6))  # Daha küçük boyut - ekranı kaplamaz
    fig.suptitle(f'{degree}. Derece 4D Polinom Regresyon', 
                 fontsize=14, fontweight='bold')
    
    # Tek bir 3D subplot oluştur (1x1 konumunda 1. grafik)
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    
    # Farklı yaş grupları için yüzey çiz (daha fazla seviye)
    age_levels = np.linspace(X[:, 0].min(), X[:, 0].max(), 4)  # 4 farklı yaş seviyesi (daha temiz görünüm)
    colors = ['blue', 'green', 'orange', 'red']
    
    for j, age_level in enumerate(age_levels):
        # Grid noktaları için 3D X matrisi hazırla
        grid_points = Study_grid.shape[0] * Study_grid.shape[1]
        X_4d = np.zeros((grid_points, 3))
        
        X_4d[:, 0] = age_level                 # Age (farklı seviyeler)
        X_4d[:, 1] = Study_grid.flatten()      # Study_Hours
        X_4d[:, 2] = Attendance_grid.flatten() # Attendance(%)
        
        # Polinom dönüşümü ve tahmin
        X_4d_poly = poly.transform(X_4d)
        Z_pred = model.predict(X_4d_poly)
        Z_grid = Z_pred.reshape(Study_grid.shape)
        
        # Her yaş seviyesi için wireframe çiz (şeffaflık ile)
        ax.plot_wireframe(Study_grid, Attendance_grid, Z_grid, 
                          color=colors[j], alpha=0.3, linewidth=0.8,
                          label=f'Yaş: {age_level:.1f}')
    
    # Gerçek veri noktalarını yaşa göre renk kodlaması ile çiz
    scatter = ax.scatter(X[:, 1], X[:, 2], y, c=X[:, 0], 
                         cmap='plasma', s=30, alpha=0.8, edgecolors='black', linewidth=0.5)
    
    # Grafik ayarları
    ax.set_title(f'Test R²={r2_scores[i][1]:.3f} | Train R²={r2_scores[i][0]:.3f}', fontsize=10, pad=10)
    ax.set_xlabel('Study Hours', fontsize=9)
    ax.set_ylabel('Attendance (%)', fontsize=9)
    ax.set_zlabel('Test Score', fontsize=9)
    
    # Yaş için renk çubuğu ekle
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1)
    cbar.set_label('Yaş (Age)', rotation=270, labelpad=15)
    
    # Görünüm açısını ayarla
    ax.view_init(elev=25, azim=45)
    
    # Legend ekle
    ax.legend(loc='upper left', fontsize=7)

    # Figürü düzenle ve göster
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # suptitle için üst boşluğu ayarlar
    
    # 3. PENCERE - HER DERECE İÇİN AYRI GÖRSEL KAYDET
    image_path = os.path.join(output_folder, f"03_{degree:02d}_Derece_4D_Polinom_Regresyon.png")
    plt.savefig(image_path, dpi=300, bbox_inches='tight')
    print(f"💾 {degree}. derece 4D grafiği kaydedildi: {image_path}")
    
    plt.show()
print("\n4D Görselleştirme tamamlandı.")

print("\n" + "="*70)
print("📁 TÜM GÖRSELLERİN KAYIT DURUMU")
print("="*70)
print(f"📂 Ana klasör: {output_folder}")
print(f"⚙️ Test verisi oranı: {test_size} ({test_size*100}%)")
print(f"🎲 Random state: {random_state}")
print(f"🔢 Analiz edilen dereceler: {degrees}")
print(f"📊 Toplam görsel sayısı: {len(degrees) + 2}")  # 6 adet 4D + 1 performans + 1 overfitting
print("\n📋 Kaydedilen görseller:")
print("-" * 50)
print(f"1️⃣ Model Performansı (6 derece): 01_Model_Performansi_Gercek_vs_Tahmin.png")
print(f"2️⃣ Overfitting Analizi: 02_Overfitting_Analizi_Egitim_vs_Test.png")
for degree in degrees:
    print(f"3️⃣ {degree}. Derece 4D Polinom: 03_{degree:02d}_Derece_4D_Polinom_Regresyon.png")

print("\n" + "="*70)
print("✅ TÜM GÖRSELLER BAŞARIYLA KAYDEDİLDİ!")
print(f"📁 Klasör konumu: {os.path.abspath(output_folder)}")
print("="*70)
