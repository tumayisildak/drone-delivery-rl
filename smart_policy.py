import numpy as np
from envs.drone_env import DroneDeliveryEnv

class SmartGreedyPolicy:
    """Akıllı açgözlü (greedy) teslimat politikası"""
    
    def __init__(self, env):
        self.env = env
        self.visited_order = []
        
    def calculate_priority_score(self, point_idx):
        """
        Her teslimat noktası için öncelik puanı hesapla
        Faktörler: mesafe, batarya durumu, kalan paket sayısı, kalan zaman
        """
        point = self.env.delivery_points[point_idx]
        
        # 1. Mesafe (yakın olanlar öncelikli)
        distance = np.linalg.norm(point - self.env.drone_pos)
        distance_score = 1.0 / (distance + 1)  # 0-1 arası normalize
        
        # 2. Depoya olan mesafe (dönüş için önemli)
        dist_to_depot = np.linalg.norm(point - self.env.depot_location)
        depot_score = 1.0 / (dist_to_depot + 1)
        
        # 3. Batarya durumu
        battery_ratio = self.env.battery / self.env.max_battery
        
        # 4. Kalan zaman (YENİ!)
        time_ratio = self.env.current_step / self.env.max_steps
        urgency_factor = 1.0 + (time_ratio * 2)  # Zaman ilerledikçe aciliyet artar
        
        # 5. Kalan paket sayısı (YENİ!)
        remaining_packages = np.sum(~self.env.packages_delivered)
        scarcity_bonus = 1.0 + (5 - remaining_packages) * 0.3  # Son paketlere bonus
        
        # Batarya düşükse depoya yakın olanları tercih et
        if battery_ratio < 0.3:
            priority = depot_score * 2.0 + distance_score * 0.5
        elif time_ratio > 0.7:  # Zaman kritikse en yakın paketi al
            priority = distance_score * 3.0 * urgency_factor
        else:
            priority = (distance_score * 2.0 + depot_score * 0.5) * scarcity_bonus
        
        return priority
    
    def select_action(self):
        """En iyi eylemi seç"""
        # Teslim edilmemiş paketleri bul
        undelivered_indices = np.where(~self.env.packages_delivered)[0]
        
        # Tüm paketler teslim edildiyse depoya dön
        if len(undelivered_indices) == 0:
            return [self.env.num_delivery_points, 1, 0]  # Depoya dön
        
        # Batarya ve zaman durumu
        battery_ratio = self.env.battery / self.env.max_battery
        time_ratio = self.env.current_step / self.env.max_steps
        
        # ACİL DURUM: Zaman çok az kaldıysa en yakın paketi al (YENİ!)
        if time_ratio > 0.8 and len(undelivered_indices) > 0:
            distances = [np.linalg.norm(self.env.delivery_points[i] - self.env.drone_pos) 
                        for i in undelivered_indices]
            nearest_idx = undelivered_indices[np.argmin(distances)]
            return [nearest_idx, 1, 0]  # Mola yok, hızlı git!
        
        # Mola kararı - sadece batarya çok düşükse ve depoya yakınsak
        take_break = 0
        if battery_ratio < 0.2:
            dist_to_depot = np.linalg.norm(self.env.drone_pos - self.env.depot_location)
            if dist_to_depot < 10:  # Depoya 10m içinde
                take_break = 1
        
        # Batarya çok düşükse ve hala paket varsa, en yakın paketi al ve depoya dön
        if battery_ratio < 0.25 and len(undelivered_indices) > 0:
            distances = [np.linalg.norm(self.env.delivery_points[i] - self.env.drone_pos) 
                        for i in undelivered_indices]
            nearest_idx = undelivered_indices[np.argmin(distances)]
            return [nearest_idx, 1, 0]
        
        # Normal durum: Öncelik puanına göre seç
        priorities = [self.calculate_priority_score(i) for i in undelivered_indices]
        best_idx = undelivered_indices[np.argmax(priorities)]
        
        # Yükseklik kararı (daha yüksekte uç, daha az rüzgar etkisi ama daha fazla enerji)
        altitude_action = 1  # Sabit tut
        if np.linalg.norm(self.env.wind) > 7:  # Güçlü rüzgar varsa
            altitude_action = 2  # Yüksel (rüzgardan kaç)
        
        return [best_idx, altitude_action, take_break]
    
    def simulate_episode(self, max_steps=200, verbose=True):
        """Bir episode simülasyonu yap"""
        obs, info = self.env.reset()
        self.visited_order = []
        
        if verbose:
            print("\n" + "="*70)
            print("AKILLI GREEDY POLİTİKA SİMÜLASYONU")
            print("="*70)
            print(f"\nTeslimat Noktaları: {self.env.num_delivery_points}")
            print(f"Başlangıç Bataryası: {self.env.max_battery}")
        
        total_distance = 0
        last_pos = self.env.drone_pos.copy()
        
        for step in range(max_steps):
            action = self.select_action()
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Mesafe takibi
            moved_distance = np.linalg.norm(self.env.drone_pos - last_pos)
            total_distance += moved_distance
            last_pos = self.env.drone_pos.copy()
            
            # Yeni teslimat olduğunda kaydet
            delivered_count = info.get('packages_delivered', 0)
            if delivered_count > len(self.visited_order):
                self.visited_order.append(action[0])
                if verbose:
                    print(f"\n✓ Paket #{len(self.visited_order)} teslim edildi!")
                    print(f"  Adım: {step+1}")
                    print(f"  Nokta: {action[0] + 1}")
                    print(f"  Batarya: {info.get('battery', self.env.battery):.1f}/{self.env.max_battery}")
                    print(f"  Toplam Mesafe: {total_distance:.1f}m")
            
            if verbose and step > 0 and step % 25 == 0:
                print(f"\n[Adım {step}] Batarya: {info.get('battery', self.env.battery):.1f}, "
                      f"Teslim: {delivered_count}/{self.env.num_delivery_points}")
            
            if terminated or truncated:
                break
        
        # Sonuçlar
        success_rate = 100 * info.get('packages_delivered', 0) / self.env.num_delivery_points
        
        if verbose:
            print("\n" + "="*70)
            print("SONUÇLAR:")
            print("="*70)
            print(f"✓ Toplam Adım: {step + 1}")
            print(f"✓ Teslim Edilen: {info.get('packages_delivered', 0)}/{self.env.num_delivery_points} ({success_rate:.1f}%)")
            print(f"✓ Kalan Batarya: {info.get('battery', self.env.battery):.1f}/{self.env.max_battery}")
            print(f"✓ Toplam Mesafe: {total_distance:.1f}m")
            print(f"✓ Toplam Ödül: {info.get('total_reward', self.env.total_reward):.2f}")
            print(f"✓ Teslimat Sırası: {[x+1 for x in self.visited_order]}")
            
            if success_rate == 100:
                print("\n🎉 Tüm paketler başarıyla teslim edildi!")
            elif success_rate >= 80:
                print("\n👍 İyi performans!")
            else:
                print("\n⚠️  Bazı paketler teslim edilemedi.")
            
            print("="*70)
        
        return {
            'steps': step + 1,
            'delivered': info.get('packages_delivered', 0),
            'battery': info.get('battery', self.env.battery),
            'total_distance': total_distance,
            'total_reward': info.get('total_reward', self.env.total_reward),
            'success_rate': success_rate,
            'order': self.visited_order
        }

def compare_strategies():
    """Rastgele vs Akıllı stratejiyi karşılaştır"""
    print("\n" + "🔬"*35)
    print("STRATEJİ KARŞILAŞTIRMASI")
    print("🔬"*35)
    
    n_trials = 10
    
    # Akıllı strateji
    print("\n1️⃣  AKILLI GREEDY STRATEJİ")
    print("-" * 70)
    
    smart_results = []
    for i in range(n_trials):
        env = DroneDeliveryEnv(num_delivery_points=5)
        policy = SmartGreedyPolicy(env)
        result = policy.simulate_episode(verbose=False)
        smart_results.append(result)
        print(f"Deneme {i+1}: Başarı={result['success_rate']:.0f}%, "
              f"Ödül={result['total_reward']:.1f}, "
              f"Mesafe={result['total_distance']:.0f}m")
    
    # Rastgele strateji
    print("\n2️⃣  RASTGELE STRATEJİ (Baseline)")
    print("-" * 70)
    
    random_results = []
    for i in range(n_trials):
        env = DroneDeliveryEnv(num_delivery_points=5)
        obs, _ = env.reset()
        
        for step in range(200):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        
        result = {
            'success_rate': 100 * info.get('packages_delivered', 0) / 5,
            'total_reward': info.get('total_reward', 0),
            'steps': step + 1
        }
        random_results.append(result)
        print(f"Deneme {i+1}: Başarı={result['success_rate']:.0f}%, "
              f"Ödül={result['total_reward']:.1f}")
    
    # Karşılaştırma
    print("\n" + "="*70)
    print("ÖZET KARŞILAŞTIRMA")
    print("="*70)
    
    smart_success = np.mean([r['success_rate'] for r in smart_results])
    smart_reward = np.mean([r['total_reward'] for r in smart_results])
    
    random_success = np.mean([r['success_rate'] for r in random_results])
    random_reward = np.mean([r['total_reward'] for r in random_results])
    
    print(f"\nAkıllı Strateji:")
    print(f"  Ortalama Başarı: {smart_success:.1f}%")
    print(f"  Ortalama Ödül: {smart_reward:.2f}")
    
    print(f"\nRastgele Strateji:")
    print(f"  Ortalama Başarı: {random_success:.1f}%")
    print(f"  Ortalama Ödül: {random_reward:.2f}")
    
    improvement = ((smart_success - random_success) / random_success * 100) if random_success > 0 else 0
    print(f"\n🎯 İyileştirme: {improvement:.1f}% daha başarılı!")
    print("="*70)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='single', 
                       choices=['single', 'compare'])
    args = parser.parse_args()
    
    if args.mode == 'single':
        env = DroneDeliveryEnv(num_delivery_points=5)
        policy = SmartGreedyPolicy(env)
        policy.simulate_episode()
    else:
        compare_strategies()