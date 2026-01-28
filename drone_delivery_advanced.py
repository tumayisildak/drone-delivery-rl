# -*- coding: utf-8 -*-
"""
Q-Learning ile Gelişmiş Drone Kargo Teslimat Sistemi
=====================================================
ZORLU VERSİYON:
- 10x10 büyük grid
- 10 teslimat noktası (şehir genelinde dağılmış)
- Kapasite: 15 kg, max 4 paket
- Batarya: 100 birim (daha uzun mesafeler için)
- 🌦️ Dinamik hava durumu (her 10 adımda değişebilir)
- ⚡ 3 farklı şarj modu
- 🚧 Engeller (no-fly zones)
- ⏰ Öncelikli teslimatlar (zaman bonusu)

Kullanım:
    python drone_delivery_advanced.py
    python drone_delivery_advanced.py --demo
    python drone_delivery_advanced.py --episodes 50000
"""

import numpy as np
import pickle
import argparse
from collections import defaultdict


# ============================================
# HAVA DURUMU SİSTEMİ
# ============================================

WEATHER_CONDITIONS = {
    'sunny': {
        'name': 'Gunesli',
        'emoji': '☀️',
        'multiplier': 1.0,
        'probability': 0.35,
        'visibility': 1.0
    },
    'cloudy': {
        'name': 'Bulutlu',
        'emoji': '☁️',
        'multiplier': 1.05,
        'probability': 0.25,
        'visibility': 0.9
    },
    'rainy': {
        'name': 'Yagmurlu', 
        'emoji': '🌧️',
        'multiplier': 1.20,
        'probability': 0.20,
        'visibility': 0.7
    },
    'windy': {
        'name': 'Ruzgarli',
        'emoji': '💨', 
        'multiplier': 1.30,
        'probability': 0.12,
        'visibility': 0.85
    },
    'stormy': {
        'name': 'Firtina',
        'emoji': '⛈️',
        'multiplier': 1.40,
        'probability': 0.08,
        'visibility': 0.5
    }
}


def get_random_weather():
    """Rastgele hava durumu seç"""
    r = np.random.random()
    cumulative = 0
    for weather_key, weather_data in WEATHER_CONDITIONS.items():
        cumulative += weather_data['probability']
        if r < cumulative:
            return weather_key
    return 'sunny'


# ============================================
# GELİŞMİŞ DRONE TESLİMAT ORTAMI
# ============================================

class AdvancedDroneDeliveryEnv:
    """
    Gelişmiş Drone Teslimat Ortamı
    
    Özellikler:
    - 10x10 grid (büyük şehir)
    - 10 teslimat noktası
    - Dinamik hava durumu
    - Öncelikli teslimatlar
    - Engel bölgeleri
    """
    
    def __init__(self, weather=None, dynamic_weather=True):
        # Grid ve kargo
        self.grid_size = 10
        self.num_cargos = 10
        self.max_weight = 15.0
        self.max_packages = 4
        
        # BATARYA
        self.max_battery = 100.0
        self.base_consumption = 1.5
        self.weight_factor = 0.18
        
        # ŞARJ SİSTEMİ (3 mod)
        self.quick_charge_amount = 25.0    # Hızlı şarj: +25 (1 adım)
        self.normal_charge_amount = 50.0   # Normal şarj: +50 (2 adım)
        self.full_charge_amount = 100.0    # Tam şarj: full (3 adım)
        self.charge_penalty_per_step = -6  # Her şarj adımı için ceza
        self.battery_dead_penalty = -200
        
        # HAVA DURUMU
        self.weather = weather
        self.dynamic_weather = dynamic_weather
        self.weather_change_interval = 10  # Her 10 adımda değişebilir
        self.current_weather = None
        self.weather_multiplier = 1.0
        
        # DEPO VE TESLİMAT NOKTALARI (10x10 grid üzerinde stratejik dağılım)
        self.depot = (5, 5)  # Merkez
        self.delivery_points = [
            (0, 0),   # Nokta 1: Kuzey-batı köşe
            (9, 0),   # Nokta 2: Kuzey-doğu köşe
            (0, 9),   # Nokta 3: Güney-batı köşe
            (9, 9),   # Nokta 4: Güney-doğu köşe
            (5, 0),   # Nokta 5: Kuzey merkez
            (0, 5),   # Nokta 6: Batı merkez
            (9, 5),   # Nokta 7: Doğu merkez
            (5, 9),   # Nokta 8: Güney merkez
            (2, 2),   # Nokta 9: İç kuzey-batı
            (7, 7),   # Nokta 10: İç güney-doğu
        ]
        
        # KARGO AĞIRLIKLARI (değişken)
        self.cargo_weights = [2.5, 3.0, 1.5, 4.0, 2.0, 3.5, 1.0, 4.5, 2.5, 3.0]
        
        # ÖNCELIKLI KARGOLAR (bonus puan)
        self.priority_cargos = {0, 3, 7}  # İlk 3 öncelikli
        self.priority_bonus = 15
        self.priority_deadline = 15  # 15 adım içinde teslim et
        
        # ENGEL BÖLGELERİ (no-fly zones) - bu bölgelerden geçiş ekstra batarya harcar
        self.obstacle_zones = [
            (3, 3), (3, 4), (4, 3),  # Merkeze yakın engel
            (6, 6), (6, 7), (7, 6),  # Diğer engel
        ]
        self.obstacle_penalty = 1.3  # %30 ekstra batarya tüketimi
        
        self._calculate_distances()
        self.reset()
    
    def _calculate_distances(self):
        """Mesafe matrisi"""
        all_locs = [self.depot] + self.delivery_points
        n = len(all_locs)
        self.distances = np.zeros((n, n))
        self.paths_through_obstacles = {}  # Hangi yollar engellerden geçiyor
        
        for i in range(n):
            for j in range(n):
                dx = all_locs[i][0] - all_locs[j][0]
                dy = all_locs[i][1] - all_locs[j][1]
                self.distances[i, j] = np.sqrt(dx*dx + dy*dy)
                
                # Engel kontrolü (basit: orta nokta engellerden geçiyor mu?)
                mid_x = (all_locs[i][0] + all_locs[j][0]) / 2
                mid_y = (all_locs[i][1] + all_locs[j][1]) / 2
                for ox, oy in self.obstacle_zones:
                    if abs(mid_x - ox) < 1.5 and abs(mid_y - oy) < 1.5:
                        self.paths_through_obstacles[(i, j)] = True
                        break
    
    def _path_has_obstacle(self, from_idx, to_idx):
        """Yol engellerden geçiyor mu?"""
        return self.paths_through_obstacles.get((from_idx, to_idx), False)
    
    def reset(self):
        """Ortamı sıfırla"""
        self.current_pos = 0
        self.at_depot = True
        
        self.loaded_cargo = set()
        self.delivered = set()
        
        self.current_weight = 0.0
        self.battery = self.max_battery
        self.charge_count = 0
        self.charging_steps = 0  # Şarj için kaç adım bekleniyor
        
        self.total_distance = 0.0
        self.steps = 0
        
        # Hava durumu belirle
        if self.weather is None:
            self.current_weather = get_random_weather()
        else:
            self.current_weather = self.weather
        
        self.weather_multiplier = WEATHER_CONDITIONS[self.current_weather]['multiplier']
        
        return self._get_state()
    
    def _maybe_change_weather(self):
        """Dinamik hava değişimi"""
        if self.dynamic_weather and self.steps > 0 and self.steps % self.weather_change_interval == 0:
            if np.random.random() < 0.4:  # %40 şansla değişir
                old_weather = self.current_weather
                self.current_weather = get_random_weather()
                self.weather_multiplier = WEATHER_CONDITIONS[self.current_weather]['multiplier']
                return old_weather != self.current_weather
        return False
    
    def _get_current_weight(self):
        """Taşınan ağırlık"""
        return sum(self.cargo_weights[i] for i in self.loaded_cargo if i not in self.delivered)
    
    def _get_battery_consumption(self, distance, from_idx=None, to_idx=None):
        """Ağırlık, hava durumu ve engellere göre batarya tüketimi"""
        current_weight = self._get_current_weight()
        base = distance * (self.base_consumption + current_weight * self.weight_factor)
        
        # Hava durumu çarpanı
        consumption = base * self.weather_multiplier
        
        # Engel bölgesi çarpanı
        if from_idx is not None and to_idx is not None:
            if self._path_has_obstacle(from_idx, to_idx):
                consumption *= self.obstacle_penalty
        
        return consumption
    
    def _get_battery_level(self):
        """Batarya seviyesi (0-5)"""
        pct = self.battery / self.max_battery
        if pct > 0.85: return 5
        if pct > 0.70: return 4
        if pct > 0.50: return 3
        if pct > 0.30: return 2
        if pct > 0.15: return 1
        return 0
    
    def _get_weather_level(self):
        """Hava durumu seviyesi (0-4)"""
        weather_map = {'sunny': 0, 'cloudy': 1, 'rainy': 2, 'windy': 3, 'stormy': 4}
        return weather_map.get(self.current_weather, 0)
    
    def _get_state(self):
        """State: (konum, depoda, batarya, hava, yüklü_mask, teslim_mask, şarj_durumu, öncelik_kaldı)"""
        battery_level = self._get_battery_level()
        weather_level = self._get_weather_level()
        
        # Kargo durumları için bitmask
        loaded_mask = sum(1 << i for i in self.loaded_cargo)
        delivered_mask = sum(1 << i for i in self.delivered)
        
        # Öncelikli kargo sayısı
        priority_remaining = len(self.priority_cargos - self.delivered)
        
        return (self.current_pos, int(self.at_depot), battery_level, 
                weather_level, loaded_mask, delivered_mask, 
                self.charging_steps, priority_remaining)
    
    def _get_valid_actions(self):
        """Geçerli aksiyonlar (0-13 arası)
        
        Depoda:
        0: Hızlı şarj (1 adım, +25)
        1-10: Kargo 1-10 yükle
        11: Teslimat için çık
        12: Normal şarj başlat/devam (2 adım, +50)
        13: Tam şarj başlat/devam (3 adım, full)
        
        Dışarıda:
        0: Depoya dön
        1-10: Teslimat noktası 1-10'a git
        """
        actions = []
        
        if self.at_depot:
            # DEPODA
            
            # Şarj devam ediyorsa
            if self.charging_steps > 0:
                actions.append(12 if self.charging_steps == 1 else 13)  # Devam et
                actions.append(11)  # Şarjı kes ve çık (eğer kargo varsa)
                return actions
            
            # Hızlı şarj
            if self.battery < self.max_battery - 5:
                actions.append(0)
            
            # Normal şarj başlat
            if self.battery < self.max_battery - 30:
                actions.append(12)
            
            # Tam şarj başlat
            if self.battery < self.max_battery - 50:
                actions.append(13)
            
            # Kargo yükle (1-10)
            for i in range(self.num_cargos):
                if i in self.loaded_cargo or i in self.delivered:
                    continue
                cargo_w = self.cargo_weights[i]
                current_w = self._get_current_weight()
                current_count = len(self.loaded_cargo) - len(self.delivered)
                
                if current_w + cargo_w <= self.max_weight and current_count < self.max_packages:
                    actions.append(i + 1)
            
            # Çık (en az 1 kargo yüklüyse)
            if len(self.loaded_cargo) > len(self.delivered):
                actions.append(11)
        
        else:
            # DIŞARIDA
            
            # Depoya dön
            dist_to_depot = self.distances[self.current_pos, 0]
            battery_needed = self._get_battery_consumption(dist_to_depot, self.current_pos, 0)
            if self.battery >= battery_needed * 0.85:
                actions.append(0)
            
            # Teslimat noktalarına git
            for i in range(self.num_cargos):
                if i in self.loaded_cargo and i not in self.delivered:
                    point_idx = i + 1
                    if self.current_pos != point_idx:
                        dist = self.distances[self.current_pos, point_idx]
                        battery_needed = self._get_battery_consumption(dist, self.current_pos, point_idx)
                        if self.battery >= battery_needed:
                            actions.append(point_idx)
        
        if not actions:
            actions.append(0)  # Default: depoya dön veya şarj
        
        return actions
    
    def step(self, action):
        """Aksiyon uygula"""
        self.steps += 1
        reward = 0
        done = False
        info = {}
        
        # Dinamik hava değişimi
        weather_changed = self._maybe_change_weather()
        if weather_changed:
            info['weather_changed'] = True
            info['new_weather'] = self.current_weather
        
        if self.at_depot:
            # === DEPODA ===
            
            if action == 0:
                # HIZLI ŞARJ (1 adım, +25)
                old_battery = self.battery
                self.battery = min(self.max_battery, self.battery + self.quick_charge_amount)
                self.charge_count += 1
                reward += self.charge_penalty_per_step
                info['action'] = f'Hizli sarj ({old_battery:.0f}→{self.battery:.0f})'
                self.charging_steps = 0
            
            elif action == 12:
                # NORMAL ŞARJ (2 adım, +50)
                old_battery = self.battery
                if self.charging_steps == 1:
                    # 2. adım - tamamla
                    self.battery = min(self.max_battery, self.battery + 25)
                    reward += self.charge_penalty_per_step
                    info['action'] = f'Normal sarj tamamlandi ({old_battery:.0f}→{self.battery:.0f})'
                    self.charging_steps = 0
                else:
                    # 1. adım - başlat
                    self.battery = min(self.max_battery, self.battery + 25)
                    self.charge_count += 1
                    reward += self.charge_penalty_per_step
                    self.charging_steps = 1
                    info['action'] = f'Normal sarj basladi ({old_battery:.0f}→{self.battery:.0f})'
            
            elif action == 13:
                # TAM ŞARJ (3 adım, full)
                old_battery = self.battery
                if self.charging_steps >= 2:
                    # 3. adım - tamamla
                    self.battery = self.max_battery
                    reward += self.charge_penalty_per_step
                    info['action'] = f'Tam sarj tamamlandi ({old_battery:.0f}→{self.battery:.0f})'
                    self.charging_steps = 0
                elif self.charging_steps == 1:
                    # 2. adım
                    self.battery = min(self.max_battery, self.battery + 25)
                    reward += self.charge_penalty_per_step
                    self.charging_steps = 2
                    info['action'] = f'Tam sarj devam ({old_battery:.0f}→{self.battery:.0f})'
                else:
                    # 1. adım - başlat
                    self.battery = min(self.max_battery, self.battery + 25)
                    self.charge_count += 1
                    reward += self.charge_penalty_per_step
                    self.charging_steps = 2
                    info['action'] = f'Tam sarj basladi ({old_battery:.0f}→{self.battery:.0f})'
            
            elif action >= 1 and action <= 10:
                # KARGO YÜKLE
                cargo_idx = action - 1
                if cargo_idx not in self.loaded_cargo and cargo_idx not in self.delivered:
                    self.loaded_cargo.add(cargo_idx)
                    reward += 3  # Yükleme bonusu
                    
                    # Öncelikli kargo bonusu
                    if cargo_idx in self.priority_cargos:
                        reward += 2
                        info['action'] = f'🔥 Oncelikli Kargo {action} yuklendi ({self.cargo_weights[cargo_idx]}kg)'
                    else:
                        info['action'] = f'Kargo {action} yuklendi ({self.cargo_weights[cargo_idx]}kg)'
                
                self.charging_steps = 0
            
            elif action == 11:
                # TESLİMAT İÇİN ÇIK
                self.at_depot = False
                self.charging_steps = 0
                info['action'] = 'Teslimat basladi'
        
        else:
            # === DIŞARIDA ===
            
            if action == 0:
                # DEPOYA DÖN
                dist = self.distances[self.current_pos, 0]
                battery_cost = self._get_battery_consumption(dist, self.current_pos, 0)
                
                if self.battery >= battery_cost:
                    self.battery -= battery_cost
                    self.total_distance += dist
                    
                    # Engel cezası bilgisi
                    if self._path_has_obstacle(self.current_pos, 0):
                        info['obstacle_path'] = True
                    
                    self.current_pos = 0
                    self.at_depot = True
                    reward -= dist * 0.03  # Dönüş cezası
                    info['action'] = f'Depoya donuldu (mesafe: {dist:.1f})'
                else:
                    self.battery = 0
                    done = True
                    reward += self.battery_dead_penalty
                    info['action'] = 'BATARYA BITTI!'
            
            elif action >= 1 and action <= 10:
                # TESLİMAT NOKTASINA GİT
                cargo_idx = action - 1
                point_idx = action
                
                dist = self.distances[self.current_pos, point_idx]
                battery_cost = self._get_battery_consumption(dist, self.current_pos, point_idx)
                
                if self.battery >= battery_cost:
                    self.battery -= battery_cost
                    self.total_distance += dist
                    
                    # Engel bilgisi
                    if self._path_has_obstacle(self.current_pos, point_idx):
                        info['obstacle_path'] = True
                    
                    self.current_pos = point_idx
                    reward -= dist * 0.02  # Mesafe cezası
                    
                    if cargo_idx in self.loaded_cargo and cargo_idx not in self.delivered:
                        self.delivered.add(cargo_idx)
                        reward += 35  # Teslimat bonusu
                        
                        # Çoklu teslimat bonusu
                        delivered_this_trip = len([d for d in self.delivered if d in self.loaded_cargo])
                        if delivered_this_trip > 1:
                            reward += 8 * (delivered_this_trip - 1)
                        
                        # Öncelikli kargo bonusu
                        if cargo_idx in self.priority_cargos:
                            if self.steps <= self.priority_deadline:
                                reward += self.priority_bonus
                                info['action'] = f'🔥 ONCELIKLI Kargo {action} ZAMANINDA TESLIM! (+{self.priority_bonus})'
                            else:
                                reward += 5  # Geç ama teslim edildi
                                info['action'] = f'🔥 Oncelikli Kargo {action} TESLIM (gec)'
                        else:
                            info['action'] = f'Kargo {action} TESLIM EDILDI!'
                    else:
                        info['action'] = f'Nokta {action}\'e gidildi'
                else:
                    self.battery = 0
                    done = True
                    reward += self.battery_dead_penalty
                    info['action'] = 'BATARYA BITTI!'
        
        # Tamamlanma kontrolü
        if len(self.delivered) == self.num_cargos:
            done = True
            reward += 150  # Temel tamamlama bonusu
            
            # Şarj bonusu
            if self.charge_count == 0:
                reward += 60
            elif self.charge_count == 1:
                reward += 35
            elif self.charge_count == 2:
                reward += 15
            
            # Hız bonusu
            if self.steps <= 20:
                reward += 80
            elif self.steps <= 30:
                reward += 50
            elif self.steps <= 40:
                reward += 25
        
        # Zaman aşımı (daha uzun)
        if self.steps >= 80:
            done = True
            reward -= 80
        
        info.update({
            'delivered': len(self.delivered),
            'loaded': len(self.loaded_cargo),
            'weight': self._get_current_weight(),
            'battery': self.battery,
            'distance': self.total_distance,
            'steps': self.steps,
            'charge_count': self.charge_count,
            'at_depot': self.at_depot,
            'weather': self.current_weather,
            'weather_multiplier': self.weather_multiplier,
            'priority_remaining': len(self.priority_cargos - self.delivered)
        })
        
        return self._get_state(), reward, done, info


# ============================================
# Q-LEARNING AGENT
# ============================================

class QLearningAgent:
    """Gelişmiş Q-Learning Agent"""
    
    def __init__(self, learning_rate=0.12, discount=0.99, epsilon=1.0):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.epsilon_min = 0.02
        self.epsilon_decay = 0.99992  # Daha yavaş decay (daha karmaşık ortam)
    
    def get_action(self, state, valid_actions, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.choice(valid_actions)
        
        q_values = {a: self.q_table[state][a] for a in valid_actions}
        max_q = max(q_values.values()) if q_values else 0
        best_actions = [a for a, q in q_values.items() if q == max_q]
        
        return np.random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, next_valid_actions, done):
        if done:
            target = reward
        else:
            next_q_values = [self.q_table[next_state][a] for a in next_valid_actions]
            max_next_q = max(next_q_values) if next_q_values else 0
            target = reward + self.gamma * max_next_q
        
        self.q_table[state][action] += self.lr * (target - self.q_table[state][action])
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filename='q_table_advanced.pkl'):
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"[OK] Q-Table kaydedildi: {filename}")
    
    def load(self, filename='q_table_advanced.pkl'):
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.q_table = defaultdict(lambda: defaultdict(float), data)
            print(f"[OK] Q-Table yuklendi: {filename}")
            return True
        except FileNotFoundError:
            return False


# ============================================
# EĞİTİM VE TEST
# ============================================

def train(episodes=50000, verbose=True, agent=None):
    """Q-Learning eğitimi (gelişmiş ortam)
    
    Args:
        episodes: Eğitim episode sayısı
        verbose: Detaylı çıktı
        agent: Mevcut agent (None ise yeni oluşturulur)
    """
    env = AdvancedDroneDeliveryEnv(weather=None, dynamic_weather=True)
    if agent is None:
        agent = QLearningAgent()
    
    rewards_history = []
    success_history = []
    weather_stats = {w: {'count': 0, 'success': 0} for w in WEATHER_CONDITIONS}
    
    if verbose:
        print("=" * 70)
        print("       Q-LEARNING EĞİTİMİ - GELİŞMİŞ DRONE TESLİMAT")
        print("=" * 70)
        print(f"📊 Episode: {episodes:,}")
        print(f"📦 Kargo: {env.num_cargos} adet ({sum(env.cargo_weights):.1f} kg toplam)")
        print(f"🔋 Batarya: {env.max_battery}")
        print(f"📍 Grid: {env.grid_size}x{env.grid_size}")
        print(f"🔥 Öncelikli kargolar: {len(env.priority_cargos)} adet")
        print(f"🚧 Engel bölgeleri: {len(env.obstacle_zones)} adet")
        print(f"🌦️ Dinamik hava: Her {env.weather_change_interval} adımda değişebilir")
        print("=" * 70)
    
    for episode in range(episodes):
        state = env.reset()
        weather = env.current_weather
        weather_stats[weather]['count'] += 1
        
        total_reward = 0
        done = False
        
        while not done:
            valid_actions = env._get_valid_actions()
            action = agent.get_action(state, valid_actions, training=True)
            next_state, reward, done, info = env.step(action)
            next_valid_actions = env._get_valid_actions()
            
            agent.update(state, action, reward, next_state, next_valid_actions, done)
            
            state = next_state
            total_reward += reward
        
        rewards_history.append(total_reward)
        success = info['delivered'] == env.num_cargos
        success_history.append(1 if success else 0)
        if success:
            weather_stats[weather]['success'] += 1
        
        agent.decay_epsilon()
        
        if verbose and (episode + 1) % 5000 == 0:
            avg_reward = np.mean(rewards_history[-2000:])
            success_rate = np.mean(success_history[-2000:]) * 100
            print(f"Episode {episode+1:6,} | Ödül: {avg_reward:8.1f} | "
                  f"Başarı: %{success_rate:5.1f} | ε: {agent.epsilon:.4f}")
    
    if verbose:
        print("=" * 70)
        print("EĞİTİM TAMAMLANDI!")
        print(f"Q-Table: {len(agent.q_table):,} state")
        print("\n🌦️ Hava Durumu Bazlı Başarı:")
        for w, data in weather_stats.items():
            if data['count'] > 0:
                rate = data['success'] / data['count'] * 100
                emoji = WEATHER_CONDITIONS[w]['emoji']
                name = WEATHER_CONDITIONS[w]['name']
                print(f"  {emoji} {name}: %{rate:.1f} ({data['success']:,}/{data['count']:,})")
        print("=" * 70)
    
    return agent, env


def test(agent, env, num_tests=25, verbose=True):
    """Test (her hava durumunda)"""
    results = {w: {'tests': 0, 'success': 0, 'rewards': [], 'steps': []} for w in WEATHER_CONDITIONS}
    
    if verbose:
        print("\n" + "=" * 70)
        print("                    TEST SONUÇLARI")
        print("=" * 70)
    
    # Her hava durumunda 5'er test
    for weather in WEATHER_CONDITIONS:
        env.weather = weather
        env.dynamic_weather = False  # Test sırasında sabit hava
        
        for test_num in range(5):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                valid_actions = env._get_valid_actions()
                action = agent.get_action(state, valid_actions, training=False)
                state, reward, done, info = env.step(action)
                total_reward += reward
            
            results[weather]['tests'] += 1
            results[weather]['rewards'].append(total_reward)
            results[weather]['steps'].append(info['steps'])
            if info['delivered'] == env.num_cargos:
                results[weather]['success'] += 1
    
    if verbose:
        print(f"{'Hava Durumu':<20} {'x Çarpan':<10} {'Başarı':<12} {'Ort.Ödül':<12} {'Ort.Adım':<10}")
        print("-" * 70)
        for w, data in results.items():
            emoji = WEATHER_CONDITIONS[w]['emoji']
            name = WEATHER_CONDITIONS[w]['name']
            mult = WEATHER_CONDITIONS[w]['multiplier']
            rate = data['success'] / data['tests'] * 100
            avg_reward = np.mean(data['rewards'])
            avg_steps = np.mean(data['steps'])
            print(f"{emoji} {name:<17} x{mult:<8.2f} %{rate:<10.0f} {avg_reward:<12.1f} {avg_steps:<10.1f}")
        
        total_success = sum(d['success'] for d in results.values())
        total_tests = sum(d['tests'] for d in results.values())
        print("-" * 70)
        print(f"{'TOPLAM':<30} %{total_success/total_tests*100:.0f} ({total_success}/{total_tests})")
        print("=" * 70)
    
    env.weather = None
    env.dynamic_weather = True
    return results


def demo(agent, env, weather=None):
    """Detaylı demo"""
    if weather:
        env.weather = weather
        env.dynamic_weather = False
    
    print("\n" + "=" * 70)
    print("             🚁 GELİŞMİŞ DRONE TESLİMAT DEMOSU")
    print("=" * 70)
    
    state = env.reset()
    
    # Hava durumu bilgisi
    w_data = WEATHER_CONDITIONS[env.current_weather]
    print(f"\n🌦️ BAŞLANGIÇ HAVA DURUMU: {w_data['emoji']} {w_data['name']}")
    print(f"   Batarya tüketimi: x{w_data['multiplier']} ({'+' if w_data['multiplier'] > 1 else ''}{(w_data['multiplier']-1)*100:.0f}%)")
    
    # Kargo bilgileri
    print("\n📦 TESLİMAT NOKTALARI (10 adet):")
    print("-" * 50)
    for i in range(env.num_cargos):
        loc = env.delivery_points[i]
        weight = env.cargo_weights[i]
        dist = env.distances[0, i+1]
        priority = "🔥" if i in env.priority_cargos else "  "
        print(f"  {priority} Nokta {i+1:2d}: Konum {loc}, Kargo: {weight:.1f} kg, Mesafe: {dist:.1f}")
    
    print(f"\n  📍 Depo: {env.depot}")
    print(f"  🔋 Batarya: {env.max_battery}")
    print(f"  ⚖️ Kapasite: {env.max_weight} kg, max {env.max_packages} paket")
    print(f"  🚧 Engel bölgeleri: {len(env.obstacle_zones)} adet")
    
    # Simülasyon
    print("\n" + "-" * 50)
    print("🚀 TESLİMAT SÜRECİ:")
    print("-" * 50)
    
    total_reward = 0
    trip = 0
    
    while True:
        valid_actions = env._get_valid_actions()
        action = agent.get_action(state, valid_actions, training=False)
        
        old_battery = env.battery
        was_at_depot = env.at_depot
        
        state, reward, done, info = env.step(action)
        total_reward += reward
        
        # Hava değişimi
        if info.get('weather_changed'):
            new_w = WEATHER_CONDITIONS[info['new_weather']]
            print(f"\n  ⚠️ HAVA DEĞİŞTİ: {new_w['emoji']} {new_w['name']} (x{new_w['multiplier']})")
        
        # Çıktı
        if was_at_depot and env.at_depot:
            if 'sarj' in info.get('action', '').lower():
                print(f"\n  ⚡ {info['action']}")
            elif 'yuklendi' in info.get('action', '').lower():
                w = env.cargo_weights[action-1]
                current_w = info['weight']
                loaded_count = info['loaded'] - info['delivered']
                print(f"  📦 {info['action']} → Toplam: {current_w:.1f} kg, {loaded_count} paket")
        elif was_at_depot and not env.at_depot:
            trip += 1
            print(f"\n  --- SEFER {trip} BAŞLADI --- 🔋 {info['battery']:.0f}")
        elif not was_at_depot and env.at_depot:
            print(f"\n  📍 DEPOYA DÖNÜLDÜ | 🔋 {info['battery']:.0f}")
        elif not was_at_depot and not env.at_depot:
            battery_used = old_battery - info['battery']
            obstacle_mark = "🚧" if info.get('obstacle_path') else ""
            if 'TESLIM' in info.get('action', ''):
                print(f"  ✅ {info['action']} | 🔋 {info['battery']:.0f} (-{battery_used:.1f}) {obstacle_mark}")
            else:
                print(f"  📍 {info['action']} | 🔋 {info['battery']:.0f} (-{battery_used:.1f}) {obstacle_mark}")
        
        if done:
            break
    
    print("\n" + "-" * 50)
    if info['delivered'] == env.num_cargos:
        print("✅ TÜM TESLİMATLAR BAŞARILI!")
    else:
        print(f"❌ BAŞARISIZ - {info['delivered']}/10 teslim edildi")
    
    print(f"   🌦️ Final hava: {WEATHER_CONDITIONS[env.current_weather]['emoji']}")
    print(f"   📊 Sefer: {trip}")
    print(f"   ⚡ Şarj: {info['charge_count']}")
    print(f"   ⏱️ Adım: {info['steps']}")
    print(f"   📏 Mesafe: {info['distance']:.1f}")
    print(f"   🔋 Final batarya: {info['battery']:.0f}")
    print(f"   🏆 Ödül: {total_reward:.1f}")
    print("=" * 70)
    
    env.weather = None
    env.dynamic_weather = True


def visualize_grid(env):
    """Grid'i görselleştir"""
    print("\n" + "=" * 50)
    print("📍 HARİTA (10x10 Grid)")
    print("=" * 50)
    
    grid = [['.' for _ in range(env.grid_size)] for _ in range(env.grid_size)]
    
    # Engeller
    for ox, oy in env.obstacle_zones:
        if 0 <= ox < env.grid_size and 0 <= oy < env.grid_size:
            grid[oy][ox] = '█'
    
    # Teslimat noktaları
    for i, (x, y) in enumerate(env.delivery_points):
        if i in env.priority_cargos:
            grid[y][x] = '★'  # Öncelikli
        else:
            grid[y][x] = str(i+1)[-1]  # Son rakam
    
    # Depo
    dx, dy = env.depot
    grid[dy][dx] = '⌂'
    
    # Yazdır
    print("  ", end="")
    for x in range(env.grid_size):
        print(f" {x}", end="")
    print()
    
    for y in range(env.grid_size):
        print(f"{y} ", end="")
        for x in range(env.grid_size):
            print(f" {grid[y][x]}", end="")
        print()
    
    print("\nSemboller:")
    print("  ⌂ = Depo")
    print("  ★ = Öncelikli teslimat noktası")
    print("  1-0 = Normal teslimat noktası")
    print("  █ = Engel bölgesi (no-fly zone)")
    print("=" * 50)


# ============================================
# ANA PROGRAM
# ============================================

def main():
    parser = argparse.ArgumentParser(description='Q-Learning Gelişmiş Drone Teslimat')
    parser.add_argument('--demo', action='store_true', help='Sadece demo')
    parser.add_argument('--episodes', type=int, default=50000, help='Episode sayısı')
    parser.add_argument('--weather', type=str, 
                        choices=['sunny', 'cloudy', 'rainy', 'windy', 'stormy'],
                        help='Demo için hava durumu')
    parser.add_argument('--load', type=str, help='Q-Table yükle')
    parser.add_argument('--map', action='store_true', help='Haritayı göster')
    parser.add_argument('--continue-training', action='store_true', dest='continue_training',
                        help='Önceki eğitimden devam et (Q-Table yükle ve eğitime devam et)')
    args = parser.parse_args()
    
    print("\n" + "🚁" * 30)
    print("\n  GELİŞMİŞ DRONE KARGO TESLİMAT SİSTEMİ")
    print("  10 Kargo | 10x10 Grid | Dinamik Hava")
    print("\n" + "🚁" * 30)
    
    env = AdvancedDroneDeliveryEnv(weather=None)
    agent = QLearningAgent()
    
    if args.map:
        visualize_grid(env)
    
    if args.load:
        agent.load(args.load)
    elif args.continue_training:
        # Önceki eğitimden devam et
        if agent.load('q_table_advanced.pkl'):
            print(f"📈 Önceki eğitimden devam ediliyor...")
            print(f"   Mevcut Q-Table: {len(agent.q_table):,} state")
            agent.epsilon = 0.15  # Düşük epsilon ile devam et (exploration az)
        else:
            print("⚠️ Önceki Q-Table bulunamadı, sıfırdan başlıyor...")
        agent, env = train(episodes=args.episodes, verbose=True, agent=agent)
        agent.save('q_table_advanced.pkl')
    elif not args.demo:
        agent, env = train(episodes=args.episodes, verbose=True)
        agent.save('q_table_advanced.pkl')
    else:
        if not agent.load('q_table_advanced.pkl'):
            print("\n⚠️ Q-Table bulunamadı, eğitim yapılıyor...")
            agent, env = train(episodes=args.episodes, verbose=True)
            agent.save('q_table_advanced.pkl')
    
    test(agent, env, verbose=True)
    
    # Harita göster
    visualize_grid(env)
    
    # Demo
    for weather in ['sunny', 'stormy']:
        demo(agent, env, weather=weather)
    
    print("\n" + "=" * 70)
    print("📊 SİSTEM ÖZETİ")
    print("=" * 70)
    print(f"  📍 Grid: {env.grid_size}x{env.grid_size}")
    print(f"  📦 Kargo: {env.num_cargos} adet ({sum(env.cargo_weights):.1f} kg)")
    print(f"  🔋 Batarya: {env.max_battery}")
    print(f"  🔥 Öncelikli kargolar: {env.priority_cargos}")
    print(f"  🚧 Engel bölgeleri: {len(env.obstacle_zones)} adet")
    print("\n  Hava Durumları:")
    for w, data in WEATHER_CONDITIONS.items():
        print(f"    {data['emoji']} {data['name']}: x{data['multiplier']} (%{data['probability']*100:.0f})")
    print(f"\n  Şarj Sistemi:")
    print(f"    ⚡ Hızlı: +{env.quick_charge_amount:.0f}, 1 adım")
    print(f"    🔌 Normal: +{env.normal_charge_amount:.0f}, 2 adım")
    print(f"    🔋 Tam: Full, 3 adım")
    print(f"\n  Q-Table: {len(agent.q_table):,} state")
    print("=" * 70)


if __name__ == "__main__":
    main()
