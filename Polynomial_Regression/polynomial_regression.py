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

# veri temizleme işlemi yapılacak
print(f"Eksik değerler temizleniyor...")
df_clean = data.dropna(subset=['Study_Hours', 'Test_Score', 'Age', 'Attendance(%)'])
df_clean = df_clean[
    (df_clean['Test_Score'] <= 100) & (df_clean['Test_Score'] >= 0) &
    (df_clean['Attendance(%)'] <= 100) & (df_clean['Attendance(%)'] >= 0) &
    (df_clean['Study_Hours'] >= 0) & (df_clean['Study_Hours'] <= 25) &
    (df_clean['Age'] >= 15) & (df_clean['Age'] <= 30)
]
print(f"Temiz veri: {len(df_clean)} öğrenci kaldı")


features = ['Age', 'Study_Hours', 'Attendance(%)'] #Bağımsız değişkenler
X = df_clean[features].values #Bağımsız değişkenler (3 özellik)
y = df_clean['Test_Score'].values #Bağımlı değişken

#optimized parametreler= 0.05 ,12345
test_size = 0.05    
random_state = 12345   

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)


output_main_folder = "output"   #Görsellerin kaydetmek çin ana klasör
if not os.path.exists(output_main_folder):
    os.makedirs(output_main_folder)

output_folder = os.path.join(output_main_folder, f"test_size={test_size}_random_state={random_state}")
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

plt.rcParams['savefig.dpi'] = 300    
plt.rcParams['savefig.format'] = 'png'
plt.rcParams['savefig.bbox'] = 'tight'

degrees = [1, 2, 3, 4, 5, 6]

# Modelleri saklamak için listeler oluşturdum
models = []
r2_scores = []
mse_scores = []

#Bütün polinom derecelerini eğitmek için ve performanslarını değerlendirmek için döngü oluşturdum
for i, degree in enumerate(degrees):
    print(f"\n{degree}. DERECE POLİNOM")

    #polinom özellikleri oluşturma
    poly = PolynomialFeatures(degree=degree)
    x_train_poly = poly.fit_transform(x_train) # Eğitim verisi için polinom dönüşümü ve öğrenmesi
    x_test_poly = poly.transform(x_test) # Test verisi için polinom dönüşümü
    print("Katsayı sayısı:", x_train_poly.shape[1]) #kaç katsayılı bir denklem olduğunu gösterir

    #Model eğitimi
    model = LinearRegression()
    model.fit(x_train_poly, y_train)

    #Tahmin - Hem eğitim hem test için
    y_train_pred = model.predict(x_train_poly) #eğitim verisi tahmini
    y_test_pred = model.predict(x_test_poly) #test verisi tahmini

    #Performans değerlendirme - Hem eğitim hem test
    train_r2 = r2_score(y_train, y_train_pred) #eğitim verisine performansı
    test_r2 = r2_score(y_test, y_test_pred) #test verisine performansı
    train_mse = mean_squared_error(y_train, y_train_pred) #eğitim verisine MSE
    test_mse = mean_squared_error(y_test, y_test_pred) #test verisine MSE
    
    print(f"EĞİTİM R² Skoru: {train_r2:.4f}")
    print(f"TEST R² Skoru: {test_r2:.4f}")
    print(f"EĞİTİM MSE: {train_mse:.4f}")
    print(f"TEST MSE: {test_mse:.4f}")
    
    # Overfitting analizi yapmak için
    r2_diff = train_r2 - test_r2
    mse_diff = test_mse - train_mse
    
    print(f"📊 R² Farkı (Eğitim-Test): {r2_diff:.4f}")
    print(f"📊 MSE Farkı (Test-Eğitim): {mse_diff:.4f}")
    
    # Sonuçları saklıyoruz 
    models.append((poly, model))
    r2_scores.append((train_r2, test_r2))
    mse_scores.append((train_mse, test_mse))

print("\n" + "="*60)

fig1, axes1 = plt.subplots(2, 3, figsize=(12, 8))  # Küçültüldü
fig1.suptitle('Model Performansı', fontsize=14, fontweight='bold')

for i, degree in enumerate(degrees):
    poly, model = models[i]
    
    # Test tahminleri
    x_test_poly = poly.transform(x_test)
    y_pred = model.predict(x_test_poly)
    
    row, col = i // 3, i % 3
    ax = axes1[row, col]
    
    # Test MSE hesaplama
    test_mse = mean_squared_error(y_test, y_pred)
    
    ax.scatter(y_test, y_pred, color='purple', alpha=0.7, edgecolor='k', s=60, 
               label='Gerçek vs Tahmin Değerleri')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2, 
            label='Mükemmel Tahmin Çizgisi (y=x)')
    
    # Başlıkta Test R² ve Test MSE göster
    ax.set_title(f'{degree}. Derece Polinom\nTest R²={r2_scores[i][1]:.3f}, Test MSE={test_mse:.3f}', fontsize=10)
    
    ax.set_xlabel('Gerçek Test Skoru')
    ax.set_ylabel('Tahmin Edilen Test Skoru')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(fontsize=8, loc='upper left')


plt.tight_layout()

# Model performansı görseli kaydet
image_path = os.path.join(output_folder, "01_Model_Performansi_Gercek_vs_Tahmin.png")
plt.savefig(image_path, dpi=300, bbox_inches='tight')

plt.show()

print("\n" + "="*60)


# OVERFITTING ANALİZ GRAFİĞİ
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))  # Küçültüldü
fig2.suptitle('Overfitting Analizi: Eğitim vs Test Performansı', fontsize=14, fontweight='bold')

#R² skorları
degrees_list = degrees
train_r2_list = [r2_scores[i][0] for i in range(len(degrees))] 
test_r2_list = [r2_scores[i][1] for i in range(len(degrees))]

ax1.plot(degrees_list, train_r2_list, 'o-', color='blue', linewidth=2, markersize=8, label='Eğitim R²')
ax1.plot(degrees_list, test_r2_list, 'o-', color='red', linewidth=2, markersize=8, label='Test R²')
ax1.fill_between(degrees_list, train_r2_list, test_r2_list, alpha=0.2, color='yellow', label='Overfitting Alanı')
#aralarındaki overfittin oranını gösterir

ax1.set_title('R² Skoru: Eğitim vs Test', fontsize=10)
ax1.set_xlabel('Polinom Derecesi', fontsize=9)
ax1.set_ylabel('R² Skoru', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xticks(degrees_list)

#MSE skorları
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


#Overfitting analizi görseli kaydediyor
image_path = os.path.join(output_folder, "02_Overfitting_Analizi_Egitim_vs_Test.png")
plt.savefig(image_path, dpi=300, bbox_inches='tight')

plt.show()

# Overfitting Analiz Tablosu
print("\nOVERFITTING ANALİZ TABLOSU:")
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

    # r^2 performansına göre en iyi modeli belirliyor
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
print("OVERFITTING ANALİZ SONUÇLARI:")
print("-"*50)
print(f"En İyi Test Performansı: {best_degree}. derece (Test R² = {best_test_r2:.3f})")


# Model karmaşıklık analizi
feature_counts = []
for i, degree in enumerate(degrees):
    poly = models[i][0]
    feature_count = poly.n_output_features_
    feature_counts.append(feature_count)
    
print(f"\nMODEL KARMAŞIKLIK ANALİZİ:")
print("-"*40)
for i, degree in enumerate(degrees):
    print(f"{degree}. derece: {feature_counts[i]} özellik")

# R^2 göre performansına göre öneri
print(f"\nÖNERİ:")
print(f"   • En güvenli seçim: {best_degree}. derece polinom")
print(f"   • En yüksek test performansı: {best_test_r2:.3f}")

# Study_Hours ve Attendance(%) için grid oluştur
study_hours_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)  # Study_Hours
attendance_range = np.linspace(X[:, 2].min(), X[:, 2].max(), 30)   # Attendance(%)
Study_grid, Attendance_grid = np.meshgrid(study_hours_range, attendance_range)


print("4 Boyutlu Polinom Regresyon")
print("="*60)
for i, degree in enumerate(degrees):
    poly, model = models[i]
    
    # Her derece için yeni bir figür oluşturuyor.
    fig = plt.figure(figsize=(8, 6))  
    fig.suptitle(f'{degree}. Derece 4D Polinom Regresyon', 
                 fontsize=14, fontweight='bold')
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    
    # Farklı yaş grupları için yüzey çiziyoruz(4.boyut için)
    age_levels = np.linspace(X[:, 0].min(), X[:, 0].max(), 4) 
    colors = ['blue', 'green', 'orange', 'red']
    
    for j, age_level in enumerate(age_levels):
       
        grid_points = Study_grid.shape[0] * Study_grid.shape[1]
        X_4d = np.zeros((grid_points, 3))
        
        # her özellik için değerleri atama
        X_4d[:, 0] = age_level                 
        X_4d[:, 1] = Study_grid.flatten()      
        X_4d[:, 2] = Attendance_grid.flatten() 
        
        # Polinom özelliklerini oluşturma ve tahmin
        X_4d_poly = poly.transform(X_4d)
        Z_pred = model.predict(X_4d_poly)
        Z_grid = Z_pred.reshape(Study_grid.shape)
        
        ax.plot_wireframe(Study_grid, Attendance_grid, Z_grid, 
                          color=colors[j], alpha=0.3, linewidth=0.8,
                          label=f'Yaş: {age_level:.1f}')
    
    # Gerçek veri noktalarını yaşa göre renk kodlaması ile çizizyoruz
    scatter = ax.scatter(X[:, 1], X[:, 2], y, c=X[:, 0], 
                         cmap='plasma', s=30, alpha=0.8, edgecolors='black', linewidth=0.5)
    
    # Grafik ayarları yapıyoruz
    ax.set_title(f'Test R²={r2_scores[i][1]:.3f} | Train R²={r2_scores[i][0]:.3f}', fontsize=10, pad=10)
    ax.set_xlabel('Study Hours', fontsize=9)
    ax.set_ylabel('Attendance (%)', fontsize=9)
    ax.set_zlabel('Test Score', fontsize=9)
    

    cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1)
    cbar.set_label('Yaş (Age)', rotation=270, labelpad=15)
    ax.view_init(elev=25, azim=45)
    ax.legend(loc='upper left', fontsize=7)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    #çıkan görselleri kaydettik
    image_path = os.path.join(output_folder, f"03_{degree:02d}_Derece_4D_Polinom_Regresyon.png")
    plt.savefig(image_path, dpi=300, bbox_inches='tight')
    
    plt.show()

print("\n" + "="*80)
print("🎯 İNTERAKTİF TAHMİN SİSTEMİ")
print("="*80)
print("Tüm modeller eğitildi! Şimdi istediğin değerlerle tahmin yapabilirsin.")
print(f"Mevcut modeller: {degrees} derece polinomlar")
print(f"En iyi model: {best_degree}. derece (Test R² = {best_test_r2:.3f})")

def interactive_prediction():
    """Kullanıcıdan girdi alarak tahmin yapan interaktif fonksiyon"""
    
    print(f"\nVeri aralıkları:")
    print(f"  • Yaş: {X[:, 0].min():.1f} - {X[:, 0].max():.1f}")
    print(f"  • Çalışma Saati: {X[:, 1].min():.1f} - {X[:, 1].max():.1f}")
    print(f"  • Devam Oranı % : {X[:, 2].min():.1f} - {X[:, 2].max():.1f}")
    
    
    while True:
        try:
            print("\n" + "-"*50)
            print("YENİ TAHMİN İÇİN DEĞERLER GİRİN:")
            
            # Kullanıcıdan değerleri al
            age = float(input(f"Yaş ({X[:, 0].min():.0f}-{X[:, 0].max():.0f}): "))
            study_hours = float(input(f"Günlük Çalışma Saati ({X[:, 1].min():.1f}-{X[:, 1].max():.1f}): "))
            attendance = float(input(f"Devam Oranı  ({X[:, 2].min():.0f}-{X[:, 2].max():.0f}): "))
            
            # Değerleri kontrol et
            if not (X[:, 0].min() <= age <= X[:, 0].max()):
                print(f"⚠️ Yaş değeri aralık dışında! ({X[:, 0].min():.0f}-{X[:, 0].max():.0f})")
                continue
            if not (X[:, 1].min() <= study_hours <= X[:, 1].max()):
                print(f"⚠️ Çalışma saati aralık dışında! ({X[:, 1].min():.1f}-{X[:, 1].max():.1f})")
                continue
            if not (X[:, 2].min() <= attendance <= X[:, 2].max()):
                print(f"⚠️ Devam oranı aralık dışında! ({X[:, 2].min():.0f}-{X[:, 2].max():.0f})")
                continue
            
            # Tahmin verisini hazırla
            user_input = np.array([[age, study_hours, attendance]])
            
            print(f"\n📊 GİRİLEN DEĞERLER:")
            print(f"  • Yaş: {age}")
            print(f"  • Günlük Çalışma Saati: {study_hours}")
            print(f"  • Devam Oranı %: {attendance} (Devamsızlık: {100-attendance:.1f}%)")
            
            print(f"\n🎯 TÜM MODEL TAHMİNLERİ:")
            print("-" * 70)
            print(f"{'Derece':<8} {'Tahmin':<10} {'Test R²':<10} {'Test MSE':<10}")
            print("-" * 70)
            
            predictions = []
            reliable_predictions = []  # Sadece güvenilir modeller (R² > 0.7)
            
            for i, degree in enumerate(degrees):
                poly, model = models[i]
                
                # Polinom dönüşümü ve tahmin
                user_input_poly = poly.transform(user_input)
                prediction = model.predict(user_input_poly)[0]
                
                # Model performansı
                test_r2 = r2_scores[i][1]
                test_mse = mse_scores[i][1]
                
                
                predictions.append((degree, prediction, test_r2, test_mse))
                
                # Tahmin değerini 0-100 arasında sınırla
                prediction_bounded = max(0, min(100, prediction))
                
                # Güvenilir modelleri ayır (R² > 0.7 ve 5. derece altı)
                if test_r2 > 0.7 and degree <= 4:
                    reliable_predictions.append(prediction_bounded)
                
                print(f"{degree:<8} {prediction_bounded:<10.1f} {test_r2:<10.3f} {test_mse:<10.1f}")
            
            # En iyi model tahmini
            best_model_idx = best_degree - 1
            best_prediction = predictions[best_model_idx][1]
            best_prediction_bounded = max(0, min(100, best_prediction))
            
            print("\n" + "="*50)
            print(f"EN İYİ MODEL TAHMİNİ ({best_degree}. derece):")
            print(f"Beklenen Test Skoru: {best_prediction_bounded:.1f}")
            
            # Performans yorumu
            if best_prediction_bounded >= 90:
                performance = "Mükemmel 🌟"
            elif best_prediction_bounded >= 80:
                performance = "Çok İyi 👍"
            elif best_prediction_bounded >= 70:
                performance = "İyi 👌"
            elif best_prediction_bounded >= 60:
                performance = "Orta 😐"
            elif best_prediction_bounded >= 50:
                performance = "Geçer 😕"
            else:
                performance = "Zayıf 😞"
            
            print(f"   Performans Değerlendirmesi: {performance}")
            print(f"   Model Güvenilirliği: Test R² = {r2_scores[best_model_idx][1]:.3f}")
            
            # Devam etmek istiyor mu?
            print("\n" + "-"*50)
            continue_prediction = input("Başka bir tahmin yapmak ister misin? (e/h): ").lower()
            
            if continue_prediction not in ['e', 'evet', 'yes', 'y']:
                print("İnteraktif tahmin sistemi kapatılıyor...")
                break
                
        except ValueError:
            print("❌ Hatalı giriş! Lütfen sayısal değer girin.")
        except KeyboardInterrupt:
            print("\n\nSistem kapatılıyor...")
            break
        except Exception as e:
            print(f"❌ Beklenmedik hata: {e}")

# İnteraktif tahmin sistemini başlat
interactive_prediction()

print("\n" + "="*80)
print("✅ POLYNOMIAL REGRESSION ANALİZİ TAMAMLANDI!")
print("="*80)
print("📊 Yapılan İşlemler:")
print("  • 6 farklı derece polinom modeli eğitildi")
print("  • Overfitting analizi yapıldı")
print("  • Tüm görseller kaydedildi")
print("  • İnteraktif tahmin sistemi kullanıldı")
print(f"\n📁 Tüm çıktılar: {os.path.abspath(output_folder)}")
print("="*80)

