#  Drone Kargo Teslimat Sistemi
## Q-Learning ile Pekiştirmeli Öğrenme

Bu proje, şehir içi kargo teslimatı yapan droneların **Q-Learning** algoritması ile optimal teslimat rotaları öğrenmesini sağlayan bir sistemdir.

---

## Özellikler

### Temel Sistem (`drone_delivery.py`)
- 6x6 grid, 5 teslimat noktası
- Kapasite: 10 kg, max 3 paket
- Batarya: 60 birim
- 4 hava durumu (Güneşli, Yağmurlu, Rüzgarlı, Fırtına)
- 2 şarj modu (Hızlı/Tam)

### Gelişmiş Sistem (`drone_delivery_advanced.py`)
- **10x10 büyük grid**
- **10 teslimat noktası**
- Kapasite: 15 kg, max 4 paket
- Batarya: 100 birim
- **5 hava durumu** (Güneşli, Bulutlu, Yağmurlu, Rüzgarlı, Fırtına)
- **3 şarj modu** (Hızlı +25, Normal +50, Tam Full)
- **Engel bölgeleri** (no-fly zones)
- **Öncelikli teslimatlar** (zaman bonusu)
- **Dinamik hava** (her 10 adımda değişebilir)

### Görselleştirme
- **Animasyon:** Drone hareketini adım adım gösterir
- **İstatistik Grafikleri:** Başarı oranları, ödül dağılımları

---

## 📊 Performans Sonuçları

**1,000,000+ Episode Eğitim Sonrası:**

| Hava Durumu | Çarpan | Başarı Oranı |
|-------------|--------|--------------|
| Güneşli | x1.00 | %100 |
| Bulutlu | x1.05 | %100 |
| Yağmurlu | x1.20 | %100 |
| Rüzgarlı | x1.30 | %96 |
| Fırtınalı | x1.40 | %95 |

**Genel Başarı: %99** | Q-Table: 637,394 state

---

## Kurulum

```bash
# Gereksinimler
pip install numpy matplotlib

# Conda ortamı (opsiyonel)
conda create -n drone python=3.10
conda activate drone
pip install numpy matplotlib
```

---

## Dosya Yapısı

```
drone-delivery-rl/
├── drone_delivery.py          # Temel sistem (5 kargo, 6x6)
├── drone_delivery_advanced.py # Gelişmiş sistem (10 kargo, 10x10)
├── visualize_drone.py         # Animasyon görselleştirme
├── stats_visualizer.py        # İstatistik grafikleri
├── q_table.pkl               # Temel sistem Q-Table
├── q_table_advanced.pkl      # Gelişmiş sistem Q-Table
├── performance_report.png    # Performans raporu
└── README.md
```

---

## Kullanım

### Temel Sistem
```bash
python drone_delivery.py              # Eğit + test
python drone_delivery.py --demo       # Sadece demo
python drone_delivery.py --episodes 50000
```

### Gelişmiş Sistem
```bash
# Sıfırdan eğitim
python drone_delivery_advanced.py --episodes 50000

# Önceki eğitimden devam et
python drone_delivery_advanced.py --continue-training --episodes 100000

# Sadece demo (eğitim yok)
python drone_delivery_advanced.py --demo

# Haritayı göster
python drone_delivery_advanced.py --map

# Belirli hava durumunda demo
python drone_delivery_advanced.py --demo --weather stormy
```

### Görselleştirme
```bash
# Animasyon
python visualize_drone.py
python visualize_drone.py --weather stormy   # Fırtınada
python visualize_drone.py --speed 0.2        # Hızlı animasyon
python visualize_drone.py --static           # Sadece son durum

# İstatistik grafikleri
python stats_visualizer.py              # 100 test
python stats_visualizer.py --test 500   # 500 test
```

---

##  Harita

```
  HARİTA (10x10 Grid)
   0 1 2 3 4 5 6 7 8 9
0  ★ . . . . 5 . . . 2
1  . . . . . . . . . .
2  . . 9 . . . . . . .
3  . . . █ █ . . . . .
4  . . . █ . . . . . .
5  6 . . . . ⌂ . . . 7
6  . . . . . . █ █ . .
7  . . . . . . █ 0 . .
8  . . . . . . . . . .
9  3 . . . . ★ . . . ★

Semboller:
  ⌂ = Depo (5,5)
  ★ = Öncelikli teslimat (bonus puan)
  1-0 = Normal teslimat noktaları
  █ = Engel bölgesi (no-fly zone, +%30 batarya)
```

---

##  Sistem Parametreleri

### Hava Durumu
| Durum | Çarpan | Olasılık |
|-------|--------|----------|
|  Güneşli | x1.00 | %35 |
|  Bulutlu | x1.05 | %25 |
|  Yağmurlu | x1.20 | %20 |
|  Rüzgarlı | x1.30 | %12 |
|  Fırtına | x1.40 | %8 |

### Şarj Sistemi
| Mod | Miktar | Adım | Ceza |
|-----|--------|------|------|
|  Hızlı | +25 | 1 | -6 |
|  Normal | +50 | 2 | -12 |
|  Tam | Full | 3 | -18 |

### Ödül Fonksiyonu
```
Kargo yükleme:         +3 (+2 öncelikli)
Teslimat:              +35
Çoklu teslimat bonus:  +8 × (n-1)
Öncelikli zamanında:   +15
Tüm teslimat:          +150
Hız bonusu:            +25/50/80 (adıma göre)
Şarjsız bitirme:       +60
Batarya bitti:         -200
Zaman aşımı:           -80
```

---

##  Q-Learning Parametreleri

```python
learning_rate = 0.12
discount = 0.99
epsilon_start = 1.0
epsilon_min = 0.02
epsilon_decay = 0.99992
```

---

##  Eğitim İpuçları

1. **İlk eğitim:** 50,000-100,000 episode ile başlayın
2. **Devam ettirme:** `--continue-training` ile daha fazla eğitin
3. **Hedef:** %80+ başarı için ~300,000 episode gerekebilir
4. **Fırtına zorluğu:** x1.40 çarpanı ile %95+ başarı mümkün

---

## 📊 Örnek Çıktı

```
======================================================================
                    TEST SONUÇLARI
======================================================================
Hava Durumu          x Çarpan   Başarı       Ort.Ödül     Ort.Adım  
----------------------------------------------------------------------
 Gunesli           x1.00     %100        976.4        28.0
 Bulutlu           x1.05     %100        976.4        28.0
 Yagmurlu          x1.20     %100        924.3        32.0
 Ruzgarli          x1.30     %100        896.4        37.0
 Firtina           x1.40     %100        922.4        34.0
----------------------------------------------------------------------
TOPLAM                         %100 (25/25)
======================================================================
```

---

##  Özelleştirme

### Zorluğu Değiştirme
`drone_delivery_advanced.py` içinde:

```python
# Kargo sayısı
self.num_cargos = 10

# Batarya
self.max_battery = 100.0

# Fırtına çarpanı
WEATHER_CONDITIONS['stormy']['multiplier'] = 1.40
```

### Yeni Teslimat Noktası Ekleme
```python
self.delivery_points = [
    (0, 0),   # Nokta 1
    (9, 0),   # Nokta 2
    # ... daha fazla koordinat
]
self.cargo_weights = [2.5, 3.0, ...]  # Ağırlıklar
```

---

##  Lisans

MIT License

---


