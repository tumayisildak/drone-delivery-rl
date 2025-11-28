import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle
from envs.drone_env import DroneDeliveryEnv
import argparse

class DroneVisualizer:
    """Drone simülasyonunu görselleştir"""
    
    def __init__(self, env):
        self.env = env
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.history = {
            'positions': [],
            'battery': [],
            'rewards': [],
            'delivered': []
        }
        
    def setup_plot(self):
        """Grafik ayarları"""
        self.ax.set_xlim(0, self.env.city_size)
        self.ax.set_ylim(0, self.env.city_size)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('X (m)', fontsize=12)
        self.ax.set_ylabel('Y (m)', fontsize=12)
        self.ax.set_title('Drone Paket Dağıtım Simülasyonu', fontsize=14, weight='bold')
        
        # Depo
        depot_circle = Circle(self.env.depot_location, 3, color='red', 
                             label='Depo', zorder=5)
        self.ax.add_patch(depot_circle)
        
        # Teslimat noktaları
        for i, point in enumerate(self.env.delivery_points):
            circle = Circle(point, 2, color='blue', alpha=0.5, zorder=3)
            self.ax.add_patch(circle)
            self.ax.text(point[0], point[1], str(i+1), 
                        ha='center', va='center', color='white', 
                        fontsize=10, weight='bold')
        
        # Drone
        self.drone_artist = Circle(self.env.drone_pos, 1.5, color='green', 
                                   label='Drone', zorder=10)
        self.ax.add_patch(self.drone_artist)
        
        # Rota çizgisi
        self.path_line, = self.ax.plot([], [], 'g--', alpha=0.5, linewidth=2)
        
        # Info text
        self.info_text = self.ax.text(0.02, 0.98, '', transform=self.ax.transAxes,
                                      verticalalignment='top', fontsize=10,
                                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        self.ax.legend(loc='upper right')
    
    def update_history(self, reward):
        """Geçmişi güncelle"""
        self.history['positions'].append(self.env.drone_pos.copy())
        self.history['battery'].append(self.env.battery)
        self.history['rewards'].append(reward)
        self.history['delivered'].append(np.sum(self.env.packages_delivered))
    
    def update_plot(self):
        """Grafiği güncelle"""
        # Drone pozisyonu
        self.drone_artist.center = self.env.drone_pos
        
        # Rota çizgisi
        if len(self.history['positions']) > 1:
            positions = np.array(self.history['positions'])
            self.path_line.set_data(positions[:, 0], positions[:, 1])
        
        # Teslim edilen paketleri işaretle
        for i, delivered in enumerate(self.env.packages_delivered):
            if delivered:
                point = self.env.delivery_points[i]
                check = self.ax.plot(point[0], point[1], 'g*', 
                                    markersize=20, zorder=4)[0]
        
        # Info text
        info = (f"Adım: {self.env.current_step}\n"
                f"Batarya: {self.env.battery:.1f}/{self.env.max_battery}\n"
                f"Teslim: {np.sum(self.env.packages_delivered)}/{self.env.num_delivery_points}\n"
                f"Toplam Ödül: {self.env.total_reward:.2f}\n"
                f"Rüzgar: ({self.env.wind[0]:.1f}, {self.env.wind[1]:.1f})")
        self.info_text.set_text(info)
    
    def simulate_episode(self, policy='random', model=None, max_steps=100, save_path=None):
        """Bir episode simülasyonu"""
        obs, info = self.env.reset()
        self.history = {k: [] for k in self.history.keys()}
        
        self.setup_plot()
        
        for step in range(max_steps):
            if policy == 'ppo' and model is not None:
                # PPO modelini kullan
                action, _ = model.predict(obs, deterministic=True)
            elif policy == 'smart':
                # Smart greedy policy kullan
                from smart_policy import SmartGreedyPolicy
                smart_policy = SmartGreedyPolicy(self.env)
                action = smart_policy.select_action()
            else:
                # Rastgele
                action = self.env.action_space.sample()
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.update_history(reward)
            self.update_plot()
            
            plt.pause(0.05)
            
            if terminated or truncated:
                break
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Görselleştirme kaydedildi: {save_path}")
        
        plt.show()
        
        return self.history

def plot_training_metrics(history):
    """Eğitim metriklerini görselleştir"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Drone Performans Metrikleri', fontsize=16, weight='bold')
    
    # Batarya
    axes[0, 0].plot(history['battery'], color='orange', linewidth=2)
    axes[0, 0].set_xlabel('Adım')
    axes[0, 0].set_ylabel('Batarya Seviyesi')
    axes[0, 0].set_title('Batarya Tüketimi')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=20, color='r', linestyle='--', label='Kritik Seviye')
    axes[0, 0].legend()
    
    # Ödüller
    axes[0, 1].plot(history['rewards'], color='green', linewidth=2)
    axes[0, 1].axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    axes[0, 1].set_xlabel('Adım')
    axes[0, 1].set_ylabel('Ödül')
    axes[0, 1].set_title('Adım Ödülleri')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Kümülatif ödül
    cumulative_rewards = np.cumsum(history['rewards'])
    axes[1, 0].plot(cumulative_rewards, color='blue', linewidth=2)
    axes[1, 0].set_xlabel('Adım')
    axes[1, 0].set_ylabel('Kümülatif Ödül')
    axes[1, 0].set_title('Toplam Kazanç')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Teslimat ilerlemesi
    axes[1, 1].plot(history['delivered'], color='purple', linewidth=2, marker='o')
    axes[1, 1].set_xlabel('Adım')
    axes[1, 1].set_ylabel('Teslim Edilen Paket Sayısı')
    axes[1, 1].set_title('Teslimat İlerlemesi')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('metrics.png', dpi=150, bbox_inches='tight')
    print("✓ Metrik grafiği kaydedildi: metrics.png")
    plt.show()

def create_trajectory_plot(history, env):
    """Drone yörüngesini 3D olarak göster"""
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    positions = np.array(history['positions'])
    
    # Yörünge
    ax.plot(positions[:, 0], positions[:, 1], 
           np.linspace(10, 30, len(positions)),
           'g-', linewidth=2, label='Drone Yörüngesi')
    
    # Teslimat noktaları
    ax.scatter(env.delivery_points[:, 0], env.delivery_points[:, 1], 
              np.zeros(len(env.delivery_points)),
              c='blue', s=200, marker='o', label='Teslimat Noktaları')
    
    # Depo
    ax.scatter([env.depot_location[0]], [env.depot_location[1]], [0],
              c='red', s=300, marker='s', label='Depo')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Yükseklik (m)')
    ax.set_title('Drone 3D Yörüngesi', fontsize=14, weight='bold')
    ax.legend()
    
    plt.savefig('trajectory_3d.png', dpi=150, bbox_inches='tight')
    print("✓ 3D yörünge kaydedildi: trajectory_3d.png")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Drone Görselleştirme')
    parser.add_argument('--num_points', type=int, default=5, 
                       help='Teslimat noktası sayısı')
    parser.add_argument('--mode', type=str, default='simulate',
                       choices=['simulate', 'metrics_only'],
                       help='Görselleştirme modu')
    parser.add_argument('--policy', type=str, default='ppo',
                       choices=['random', 'ppo', 'smart'],
                       help='Kullanılacak politika')
    parser.add_argument('--model_path', type=str, default='models/ppo_drone',
                       help='PPO model dosyası')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("DRONE GÖRSELLEŞTİRME")
    print("="*60)
    print(f"Politika: {args.policy.upper()}")
    
    env = DroneDeliveryEnv(num_delivery_points=args.num_points)
    visualizer = DroneVisualizer(env)
    
    # Model yükleme
    model = None
    if args.policy == 'ppo':
        try:
            from stable_baselines3 import PPO
            model = PPO.load(args.model_path)
            print(f"✓ PPO modeli yüklendi: {args.model_path}")
        except Exception as e:
            print(f"⚠️  Model yüklenemedi: {e}")
            print("Rastgele politika kullanılacak...")
            args.policy = 'random'
    
    if args.mode == 'simulate':
        print("\nSimülasyon başlıyor...")
        print("(Pencereyi kapatmak için ESC tuşuna basın)")
        history = visualizer.simulate_episode(
            policy=args.policy,
            model=model,
            max_steps=150,
            save_path=f'simulation_{args.policy}.png'
        )
        
        # Metrikleri göster
        plot_training_metrics(history)
        create_trajectory_plot(history, env)
    
    print("\n✓ Görselleştirme tamamlandı!")

if __name__ == "__main__":
    main()