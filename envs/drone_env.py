import gymnasium as gym
import numpy as np
from gymnasium import spaces

class DroneDeliveryEnv(gym.Env):
    """Paket dağıtım dronu için pekiştirmeli öğrenme ortamı"""
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(self, num_delivery_points=5, max_battery=100, city_size=100):
        super().__init__()
        
        self.num_delivery_points = num_delivery_points
        self.max_battery = max_battery
        self.city_size = city_size
        self.depot_location = np.array([city_size/2, city_size/2])
        
        # Eylem uzayı: hangi teslimat noktasına git + yükseklik + mola
        # [teslimat_noktası_indeksi, yükseklik_delta, mola_yapma]
        self.action_space = spaces.MultiDiscrete([num_delivery_points + 1, 3, 2])
        
        # Durum uzayı: [drone_x, drone_y, drone_z, batarya, rüzgar_x, rüzgar_y, 
        #                teslim_edilenler (bit array), kalan_süre]
        obs_dim = 4 + 2 + num_delivery_points + 1
        self.observation_space = spaces.Box(
            low=0, high=max(city_size, max_battery), 
            shape=(obs_dim,), dtype=np.float32
        )
        
        self.current_step = 0
        self.max_steps = 200
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Rastgele teslimat noktaları oluştur
        self.delivery_points = np.random.rand(self.num_delivery_points, 2) * self.city_size
        self.packages_delivered = np.zeros(self.num_delivery_points, dtype=bool)
        
        # Drone başlangıç durumu
        self.drone_pos = self.depot_location.copy()
        self.drone_altitude = 10.0
        self.battery = self.max_battery
        
        # Hava durumu (rüzgar)
        self.wind = np.random.randn(2) * 5
        
        self.current_step = 0
        self.total_reward = 0
        
        return self._get_obs(), {}
    
    def _get_obs(self):
        """Mevcut gözlemi döndür"""
        obs = np.concatenate([
            self.drone_pos,
            [self.drone_altitude],
            [self.battery],
            self.wind,
            self.packages_delivered.astype(np.float32),
            [self.current_step / self.max_steps]
        ])
        return obs.astype(np.float32)
    
    def step(self, action):
        target_idx, altitude_change, take_break = action
        
        reward = 0
        terminated = False
        truncated = False
        
        # Mola kararı
        if take_break == 1:
            self.battery = min(self.battery + 10, self.max_battery)
            reward -= 1  # Zaman kaybı cezası
            self.current_step += 1
            
            info = {
                'packages_delivered': np.sum(self.packages_delivered),
                'battery': self.battery,
                'total_reward': self.total_reward + reward
            }
            return self._get_obs(), reward, terminated, truncated, info
        
        # Yükseklik değişimi
        altitude_delta = (altitude_change - 1) * 5  # -5, 0, +5
        self.drone_altitude = np.clip(self.drone_altitude + altitude_delta, 5, 50)
        
        # Hedef belirleme
        if target_idx < self.num_delivery_points:
            target = self.delivery_points[target_idx]
        else:
            target = self.depot_location  # Depoya dön
        
        # Hareket ve batarya tüketimi (daha gerçekçi)
        distance = np.linalg.norm(target - self.drone_pos)
        battery_cost = distance * 0.15 + abs(altitude_delta) * 0.1  # Daha düşük tüketim
        battery_cost *= (1 + np.linalg.norm(self.wind) * 0.05)  # Rüzgar etkisi azaltıldı
        
        if self.battery < battery_cost:
            # Batarya yetersiz - acil iniş
            reward -= 20
            terminated = True
        else:
            self.battery -= battery_cost
            self.drone_pos = target.copy()
            
            # Teslimat kontrolü (daha esnek)
            if target_idx < self.num_delivery_points and not self.packages_delivered[target_idx]:
                if distance < 5:  # Daha geniş teslimat alanı
                    self.packages_delivered[target_idx] = True
                    reward += 10  # Başarılı teslimat
                    
                    # Zaman bonusu
                    time_bonus = max(0, (self.max_steps - self.current_step) / self.max_steps * 3)
                    reward += time_bonus
            
            # Depoya dönüş bonusu (daha esnek)
            if target_idx == self.num_delivery_points:
                if np.linalg.norm(self.drone_pos - self.depot_location) < 5:
                    if np.all(self.packages_delivered):
                        reward += 15  # Tüm teslimatlar tamamlandı
                    else:
                        reward -= 5  # Erken dönüş cezası
        
        # Zaman cezası
        reward -= 0.1
        
        # Batarya kritik seviyede uyarı
        if self.battery < 20:
            reward -= 2
        
        # Rüzgar değişimi
        if self.current_step % 10 == 0:
            self.wind += np.random.randn(2) * 2
            self.wind = np.clip(self.wind, -10, 10)
        
        self.current_step += 1
        if self.current_step >= self.max_steps:
            truncated = True
            if not np.all(self.packages_delivered):
                reward -= 8 * np.sum(~self.packages_delivered)  # Geciken teslimat cezası
        
        # Tüm paketler teslim edildi ve depoya döndü (daha esnek kontrol)
        if np.all(self.packages_delivered) and np.linalg.norm(self.drone_pos - self.depot_location) < 5:
            terminated = True
            reward += 5  # Görev tamamlama bonusu
        
        self.total_reward += reward
        
        info = {
            'packages_delivered': np.sum(self.packages_delivered),
            'battery': self.battery,
            'total_reward': self.total_reward
        }
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def render(self):
        if self.render_mode == 'human':
            print(f"Step: {self.current_step}, Battery: {self.battery:.1f}, "
                  f"Delivered: {np.sum(self.packages_delivered)}/{self.num_delivery_points}")