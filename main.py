import sys
import os
import argparse
import numpy as np
from envs.drone_env import DroneDeliveryEnv
from tsp_solver import HybridTSPSolver, compare_methods

def demo_smart_policy():
    """Akıllı greedy politika ile demo"""
    print("\n" + "="*60)
    print("AKILLI GREEDY POLİTİKA DEMO")
    print("="*60)
    
    from smart_policy import SmartGreedyPolicy
    
    env = DroneDeliveryEnv(num_delivery_points=5, max_battery=100, city_size=100)
    policy = SmartGreedyPolicy(env)
    policy.simulate_episode(max_steps=200, verbose=True)

def demo_environment():
    """Ortamı manuel olarak test et"""
    print("\n" + "="*60)
    print("DRONE ORTAMI DEMO")
    print("="*60)
    
    env = DroneDeliveryEnv(num_delivery_points=5, max_battery=100, city_size=100)
    obs, info = env.reset()
    
    print(f"\nBaşlangıç Durumu:")
    print(f"  Teslimat Noktası Sayısı: {env.num_delivery_points}")
    print(f"  Batarya Kapasitesi: {env.max_battery}")
    print(f"  Şehir Boyutu: {env.city_size}x{env.city_size}")
    print(f"  Depo Konumu: {env.depot_location}")
    
    print(f"\nTeslimat Noktaları:")
    for i, point in enumerate(env.delivery_points):
        print(f"  Nokta {i+1}: ({point[0]:.2f}, {point[1]:.2f})")
    
    # Akıllı strateji: En yakın noktaya git
    print(f"\n--- Akıllı Teslimat Stratejisi Başlıyor ---")
    
    delivered_count = 0
    for step in range(50):  # Daha uzun simülasyon
        # En yakın teslim edilmemiş noktayı bul
        undelivered_indices = np.where(~env.packages_delivered)[0]
        
        if len(undelivered_indices) > 0:
            distances = [np.linalg.norm(env.delivery_points[i] - env.drone_pos) 
                        for i in undelivered_indices]
            nearest_idx = undelivered_indices[np.argmin(distances)]
            
            action = [nearest_idx, 1, 0]  # En yakın nokta, yükseklik sabit, mola yok
        else:
            # Tüm paketler teslim edildi, depoya dön
            action = [env.num_delivery_points, 1, 0]
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if info.get('packages_delivered', 0) > delivered_count:
            delivered_count = info.get('packages_delivered', 0)
            print(f"\n✓ Adım {step+1}: Paket Teslim Edildi!")
            print(f"  Toplam Teslim: {delivered_count}/{env.num_delivery_points}")
            print(f"  Batarya: {info.get('battery', env.battery):.1f}")
            print(f"  Ödül: {reward:.2f}")
        
        if step % 10 == 0 and step > 0:
            print(f"\nAdım {step}: Batarya={info.get('battery', env.battery):.1f}, "
                  f"Teslim={info.get('packages_delivered', 0)}/{env.num_delivery_points}")
        
        if terminated or truncated:
            print(f"\n{'='*60}")
            if terminated:
                print("✓ Görev Başarıyla Tamamlandı!")
            else:
                print("⚠️  Görev Zaman Aşımına Uğradı")
            break
    
    print(f"\n{'='*60}")
    print(f"SONUÇLAR:")
    print(f"  Toplam Adım: {step+1}")
    print(f"  Teslim Edilen: {info.get('packages_delivered', 0)}/{env.num_delivery_points}")
    print(f"  Kalan Batarya: {info.get('battery', env.battery):.1f}/{env.max_battery}")
    print(f"  Toplam Ödül: {info.get('total_reward', env.total_reward):.2f}")
    print(f"  Başarı Oranı: {100*info.get('packages_delivered', 0)/env.num_delivery_points:.1f}%")
    print(f"{'='*60}")

def demo_tsp_solver():
    """TSP çözücüyü demo et"""
    print("\n" + "="*60)
    print("TSP ÇÖZÜCÜ DEMO")
    print("="*60)
    
    # Örnek teslimat noktaları
    np.random.seed(42)
    depot = [50, 50]
    points = [
        [20, 30],
        [70, 80],
        [40, 60],
        [85, 25],
        [15, 75]
    ]
    
    print(f"\nDepo Konumu: {depot}")
    print(f"Teslimat Noktaları:")
    for i, point in enumerate(points):
        print(f"  Nokta {i+1}: {point}")
    
    # Farklı yöntemleri karşılaştır
    results = compare_methods(points, depot)
    
    # Görselleştirme
    solver = HybridTSPSolver(points, depot)
    
    for method, solution in results.items():
        plt = solver.visualize_solution(solution)
        filename = f'tsp_{method}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"\n✓ {method} görselleştirmesi kaydedildi: {filename}")
        plt.close()

def hybrid_solution():
    """Hibrit çözüm: TSP + RL"""
    print("\n" + "="*60)
    print("HİBRİT ÇÖZÜM: TSP + RL")
    print("="*60)
    
    # 1. TSP ile başlangıç rotası bul
    np.random.seed(123)
    depot = [50, 50]
    points = np.random.rand(6, 2) * 100
    
    print("\n1️⃣  TSP ile başlangıç rotası hesaplanıyor...")
    solver = HybridTSPSolver(points, depot)
    tsp_solution = solver.solve_with_method('two_opt')
    
    print(f"   TSP Rotası: {tsp_solution['route']}")
    print(f"   Toplam Mesafe: {tsp_solution['distance']:.2f}")
    print(f"   Batarya Uygun: {'✓' if tsp_solution['feasible'] else '✗'}")
    
    # 2. RL ile dinamik optimizasyon
    print("\n2️⃣  RL ile dinamik optimizasyon...")
    print("   (Not: Tam RL eğitimi için train_ppo.py kullanın)")
    
    env = DroneDeliveryEnv(num_delivery_points=len(points))
    env.delivery_points = points
    
    obs, info = env.reset()
    total_reward = 0
    
    # TSP rotasını takip et (basitleştirilmiş)
    for i in range(1, len(tsp_solution['route']) - 1):
        target_idx = tsp_solution['route'][i] - 1
        action = [target_idx, 1, 0]  # Hedef, yükseklik sabit, mola yok
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            break
    
    print(f"   RL Toplam Ödül: {total_reward:.2f}")
    print(f"   Teslim Edilen: {info['packages_delivered']}/{len(points)}")
    
    # Görselleştirme
    plt = solver.visualize_solution(tsp_solution, 
                                     title="Hibrit Çözüm: TSP Başlangıç Rotası")
    plt.savefig('hybrid_solution.png', dpi=150, bbox_inches='tight')
    print("\n✓ Hibrit çözüm görselleştirmesi: hybrid_solution.png")

def main():
    parser = argparse.ArgumentParser(
        description='Drone Paket Dağıtım Sistemi - RL + TSP Hibrit Çözüm'
    )
    
    parser.add_argument('--mode', type=str, 
                       choices=['demo_env', 'demo_tsp', 'hybrid', 'smart', 'all'],
                       default='all',
                       help='Çalıştırılacak mod')
    
    args = parser.parse_args()
    
    print("\n" + "🚁"*30)
    print("DRONE PAKET DAĞITIM SİSTEMİ")
    print("Pekiştirmeli Öğrenme + TSP Hibrit Çözüm")
    print("🚁"*30)
    
    if args.mode == 'demo_env' or args.mode == 'all':
        demo_environment()
    
    if args.mode == 'smart' or args.mode == 'all':
        demo_smart_policy()
    
    if args.mode == 'demo_tsp' or args.mode == 'all':
        demo_tsp_solver()
    
    if args.mode == 'hybrid' or args.mode == 'all':
        hybrid_solution()
    
    print("\n" + "="*60)
    print("✓ İşlem tamamlandı!")
    print("="*60)
    print("\nSonraki adımlar:")
    print("  • Akıllı strateji için: python main.py --mode smart")
    print("  • Model eğitimi için: python train/train_ppo.py --mode train")
    print("  • Model testi için: python train/train_ppo.py --mode test")
    print("  • Görselleştirme için: python visualize.py")
    print("  • Strateji karşılaştırma için: python smart_policy.py --mode compare")

if __name__ == "__main__":
    main()