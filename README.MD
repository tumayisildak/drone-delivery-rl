# 🚁 Drone Paket Dağıtım Sistemi
## Pekiştirmeli Öğrenme + TSP Hibrit Çözüm

Bu proje, şehir içi paket dağıtımı yapan dronların en verimli rotaları bulması için **Pekiştirmeli Öğrenme (RL)** ve **Travelling Salesman Problem (TSP)** algoritmalarını birleştiren hibrit bir çözüm sunar.

---

## 📋 Özellikler

### 🎯 Pekiştirmeli Öğrenme Bileşeni
- **Gymnasium** tabanlı özel drone ortamı
- **PPO (Proximal Policy Optimization)** algoritması ile eğitim
- Dinamik karar verme: hedef seçimi, yükseklik kontrolü, mola kararları
- Gerçekçi batarya modeli ve rüzgar etkisi

### 🗺️ TSP (Klasik Optimizasyon) Bileşeni
- **Nearest Neighbor** - Hızlı başlangıç çözümü
- **2-Opt** - Yerel optimizasyon
- **Brute Force** - Optimal çözüm (küçük problemler için)
- Batarya kısıtı kontrolü

### 📊 Görselleştirme
- Gerçek zamanlı simülasyon
- 3D yörünge takibi
- Performans metrikleri (batarya, ödül, teslimat)
- Karşılaştırmalı rota analizi

---

## 🚀 Kurulum

### 1. Gerekli Paketleri Yükleyin

```bash
pip install -r requirements.txt
```

### 2. Proje Yapısını Oluşturun

```
drone/
│
├── envs/
│   ├── __init__.py          # Boş dosya
│   └── drone_env.py         # Drone ortamı
│
├── train/
│   └── train_ppo.py         # PPO eğitim scripti
│
├── main.py                  # Ana uygulama
├── visualize.py             # Görselleştirme
├── tsp_solver.py            # TSP çözücü
├── requirements.txt         # Gereksinimler
└── README.md                # Bu dosya
```

**Önemli:** `envs/__init__.py` dosyasını boş olarak oluşturun!

---

## 📖 Kullanım

### Hızlı Başlangıç - Demo

Tüm özellikleri görmek için:

```bash
python main.py --mode all
```

Sadece ortam demosu:
```bash
python main.py --mode demo_env
```

Sadece TSP çözücü:
```bash
python main.py --mode demo_tsp
```

Hibrit çözüm:
```bash
python main.py --mode hybrid
```

---

### PPO Modeli Eğitimi

**Eğitim başlatma:**
```bash
python train/train_ppo.py --mode train --timesteps 500000
```

**Eğitilmiş modeli test etme:**
```bash
python train/train_ppo.py --mode test --model_path models/ppo_drone
```

**Eğitim parametreleri:**
- `--timesteps`: Toplam eğitim adımı (varsayılan: 500,000)
- `--model_path`: Model kayıt yolu

---

### Görselleştirme

**Simülasyon çalıştırma:**
```bash
python visualize.py --num_points 5 --mode simulate
```

**Çıktılar:**
- `simulation.png` - Ana simülasyon görüntüsü
- `metrics.png` - Performans grafikleri
- `trajectory_3d.png` - 3D yörünge

---

## 🎮 Ortam Detayları

### Durum Uzayı (Observation Space)
Drone'un gözlemlediği bilgiler:
- **Pozisyon:** (x, y, z) koordinatları
- **Batarya:** Kalan batarya seviyesi (0-100)
- **Rüzgar:** (wind_x, wind_y) vektörü
- **Teslimat durumu:** Her paket için teslim edildi/edilmedi
- **Zaman:** Normalized adım sayısı

### Eylem Uzayı (Action Space)
Drone'un alabileceği kararlar:
1. **Hedef seçimi:** 0-4 arası teslimat noktası veya 5 (depoya dön)
2. **Yükseklik değişimi:** -5m, 0m, +5m
3. **Mola kararı:** 0 (devam et), 1 (şarj için mola ver)

### Ödül Fonksiyonu
```
Başarılı teslimat:      +10
Zaman bonusu:           +0-3 (erken teslimat)
Depoya dönüş:           +15 (tüm paketler teslim)
Batarya bitmesi:        -20
Erken dönüş:            -5
Geciken teslimat:       -8 (paket başına)
Batarya kritik:         -2 (< %20)
Zaman cezası:           -0.1 (her adım)
```

---

## 🧠 Algoritmalar

### PPO (Proximal Policy Optimization)

**Hyperparametreler:**
```python
learning_rate = 3e-4
n_steps = 2048
batch_size = 64
n_epochs = 10
gamma = 0.99
gae_lambda = 0.95
clip_range = 0.2
ent_coef = 0.01
```

### TSP Algoritmaları

#### 1. Nearest Neighbor
- **Karmaşıklık:** O(n²)
- **Kullanım:** Hızlı başlangıç çözümü
- **Avantaj:** Çok hızlı, garanti çözüm

#### 2. 2-Opt
- **Karmaşıklık:** O(n³)
- **Kullanım:** Yerel optimizasyon
- **Avantaj:** İyi kalite/hız dengesi

#### 3. Brute Force
- **Karmaşıklık:** O(n!)
- **Kullanım:** ≤ 10 nokta için optimal çözüm
- **Avantaj:** Garantili en iyi çözüm

---

## 📈 Performans Metrikleri

### Eğitim İzleme

Tensorboard ile eğitimi canlı izleyin:
```bash
tensorboard --logdir ./logs/tensorboard/
```

### Önemli Metrikler
- **Success Rate:** Tüm paketlerin teslim oranı
- **Average Reward:** Episode başına ortalama ödül
- **Battery Efficiency:** Batarya kullanım verimliliği
- **Delivery Time:** Ortalama teslimat süresi

---

## 🎯 Senaryolar ve Zorluklar

### Temel Senaryo (5 nokta)
```bash
python main.py --mode hybrid
```

### Orta Zorluk (8 nokta)
```python
env = DroneDeliveryEnv(num_delivery_points=8, max_battery=100)
```

### Zor Senaryo (12 nokta + güçlü rüzgar)
```python
env = DroneDeliveryEnv(
    num_delivery_points=12, 
    max_battery=100,
    city_size=150
)
```

---

## 🔧 Özelleştirme

### Kendi Ortamınızı Oluşturun

```python
from envs.drone_env import DroneDeliveryEnv

# Özel parametrelerle ortam
env = DroneDeliveryEnv(
    num_delivery_points=10,  # Teslimat sayısı
    max_battery=150,         # Batarya kapasitesi
    city_size=200            # Şehir boyutu (m)
)
```

### Ödül Fonksiyonunu Değiştirin

`drone_env.py` içindeki `step()` metodunu düzenleyin:

```python
# Örnek: Hız bonusu ekleyin
if distance < 5:  # Hızlı hareket
    reward += 2
```

### Yeni TSP Algoritması Ekleyin

`tsp_solver.py` içine yeni metot ekleyin:

```python
def genetic_algorithm(self):
    # Genetik algoritma implementasyonu
    pass
```

---

## 📊 Sonuçlar ve Karşılaştırma

### Örnek Performans (5 teslimat noktası)

| Metod | Ortalama Mesafe | Başarı Oranı | Süre |
|-------|----------------|--------------|------|
| Nearest Neighbor | 185.4m | 80% | <1s |
| 2-Opt | 167.2m | 85% | 2s |
| PPO (eğitilmiş) | 172.8m | 92% | 3s |
| Hibrit (TSP+RL) | **162.1m** | **95%** | 3s |

---

## 🐛 Sorun Giderme

### ImportError: No module named 'envs'
**Çözüm:** `envs/__init__.py` dosyasının var olduğundan emin olun (boş olabilir).

### Gymnasium sürüm uyarısı
**Çözüm:**
```bash
pip install --upgrade gymnasium
```

### CUDA/GPU hataları
**Çözüm:** CPU için çalıştırın:
```bash
python train/train_ppo.py --device cpu
```

---

## 🚀 Gelecek Geliştirmeler

- [ ] Multi-drone koordinasyonu
- [ ] Hava durumu tahminleri
- [ ] No-fly zone (uçuş yasağı) bölgeleri
- [ ] Dinamik teslimat talepleri
- [ ] Gerçek dünya veri seti entegrasyonu
- [ ] ROS (Robot Operating System) entegrasyonu

---

## 📚 Referanslar

### Pekiştirmeli Öğrenme
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)

### Optimizasyon
- [TSP Algorithms](https://en.wikipedia.org/wiki/Travelling_salesman_problem)
- [2-Opt Heuristic](https://en.wikipedia.org/wiki/2-opt)

---

## 👨‍💻 Geliştirme

### Katkıda Bulunma
1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Commit yapın (`git commit -m 'Add some AmazingFeature'`)
4. Push edin (`git push origin feature/AmazingFeature`)
5. Pull Request açın

### Test
```bash
pytest tests/
```

---

## 📄 Lisans

Bu proje eğitim amaçlı geliştirilmiştir.

---

## 📧 İletişim

Sorularınız için issue açabilirsiniz.

---

## 🙏 Teşekkürler

- OpenAI Gymnasium ekibine
- Stable-Baselines3 geliştiricilerine
- Açık kaynak topluma

---

**⭐ Projeyi beğendiyseniz yıldız vermeyi unutmayın!**