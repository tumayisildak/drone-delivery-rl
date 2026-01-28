# -*- coding: utf-8 -*-
"""
Drone Teslimat Gorsellistirme
=============================
Egitilmis Q-Learning ajaninin teslimat surecini animasyonlu gosterir.

Kullanim:
    python visualize_drone.py
    python visualize_drone.py --weather stormy
    python visualize_drone.py --speed 0.3
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np
import argparse
import pickle
from collections import defaultdict

# Ana modulden import
from drone_delivery_advanced import (
    AdvancedDroneDeliveryEnv, 
    QLearningAgent, 
    WEATHER_CONDITIONS
)


class DroneVisualizer:
    """Drone teslimat gorsellestiricisi"""
    
    def __init__(self, env, agent, speed=0.5):
        self.env = env
        self.agent = agent
        self.speed = speed  # Animasyon hizi (saniye)
        
        # Renk paleti
        self.colors = {
            'depot': '#2ECC71',        # Yesil
            'priority': '#E74C3C',      # Kirmizi
            'normal': '#3498DB',        # Mavi
            'delivered': '#95A5A6',     # Gri
            'drone': '#F39C12',         # Turuncu
            'obstacle': '#2C3E50',      # Koyu
            'path': '#9B59B6',          # Mor
            'grid': '#ECF0F1',          # Acik gri
        }
        
        # Hava durumu renkleri
        self.weather_colors = {
            'sunny': '#F1C40F',
            'cloudy': '#BDC3C7',
            'rainy': '#3498DB',
            'windy': '#1ABC9C',
            'stormy': '#8E44AD'
        }
        
        # Hava durumu isimleri (ASCII)
        self.weather_names = {
            'sunny': 'Gunesli',
            'cloudy': 'Bulutlu',
            'rainy': 'Yagmurlu',
            'windy': 'Ruzgarli',
            'stormy': 'Firtina'
        }
        
        self.history = []
        self.current_step = 0
        
    def collect_episode(self):
        """Bir episode'u simule et ve gecmisi kaydet"""
        state = self.env.reset()
        self.history = []
        
        # Baslangic durumu
        self.history.append({
            'pos': self.env.current_pos,
            'at_depot': self.env.at_depot,
            'battery': self.env.battery,
            'loaded': set(self.env.loaded_cargo),
            'delivered': set(self.env.delivered),
            'weather': self.env.current_weather,
            'action': 'Baslangic',
            'step': 0
        })
        
        done = False
        while not done:
            valid_actions = self.env._get_valid_actions()
            action = self.agent.get_action(state, valid_actions, training=False)
            state, reward, done, info = self.env.step(action)
            
            self.history.append({
                'pos': self.env.current_pos,
                'at_depot': self.env.at_depot,
                'battery': self.env.battery,
                'loaded': set(self.env.loaded_cargo),
                'delivered': set(self.env.delivered),
                'weather': self.env.current_weather,
                'action': info.get('action', ''),
                'step': info['steps']
            })
        
        return info
    
    def draw_frame(self, frame_idx):
        """Tek bir frame ciz"""
        self.ax.clear()
        
        if frame_idx >= len(self.history):
            frame_idx = len(self.history) - 1
        
        frame = self.history[frame_idx]
        
        # Grid ciz
        for i in range(self.env.grid_size + 1):
            self.ax.axhline(y=i, color=self.colors['grid'], linewidth=0.5)
            self.ax.axvline(x=i, color=self.colors['grid'], linewidth=0.5)
        
        # Engeller
        for ox, oy in self.env.obstacle_zones:
            rect = patches.Rectangle((ox, oy), 1, 1, 
                                      facecolor=self.colors['obstacle'], 
                                      alpha=0.7)
            self.ax.add_patch(rect)
            self.ax.text(ox + 0.5, oy + 0.5, 'X', ha='center', va='center',
                        fontsize=12, color='white', fontweight='bold')
        
        # Depo
        dx, dy = self.env.depot
        depot_circle = patches.Circle((dx + 0.5, dy + 0.5), 0.4,
                                       facecolor=self.colors['depot'],
                                       edgecolor='white', linewidth=2)
        self.ax.add_patch(depot_circle)
        self.ax.text(dx + 0.5, dy + 0.5, 'D', ha='center', va='center', 
                     fontsize=14, color='white', fontweight='bold')
        
        # Teslimat noktalari
        for i, (x, y) in enumerate(self.env.delivery_points):
            if i in frame['delivered']:
                color = self.colors['delivered']
                marker = 'OK'
            elif i in self.env.priority_cargos:
                color = self.colors['priority']
                marker = '*'
            else:
                color = self.colors['normal']
                marker = str(i + 1)
            
            circle = patches.Circle((x + 0.5, y + 0.5), 0.35,
                                     facecolor=color,
                                     edgecolor='white', linewidth=1.5)
            self.ax.add_patch(circle)
            self.ax.text(x + 0.5, y + 0.5, marker, ha='center', va='center',
                        fontsize=9, color='white', fontweight='bold')
        
        # Drone
        if frame['at_depot']:
            drone_x, drone_y = self.env.depot
        else:
            idx = frame['pos']
            if idx == 0:
                drone_x, drone_y = self.env.depot
            else:
                drone_x, drone_y = self.env.delivery_points[idx - 1]
        
        drone = patches.FancyBboxPatch((drone_x + 0.15, drone_y + 0.15), 0.7, 0.7,
                                        boxstyle="round,pad=0.1",
                                        facecolor=self.colors['drone'],
                                        edgecolor='black', linewidth=2)
        self.ax.add_patch(drone)
        self.ax.text(drone_x + 0.5, drone_y + 0.5, 'DRONE', ha='center', va='center',
                    fontsize=7, fontweight='bold')
        
        # Ayarlar
        self.ax.set_xlim(0, self.env.grid_size)
        self.ax.set_ylim(0, self.env.grid_size)
        self.ax.set_aspect('equal')
        self.ax.invert_yaxis()
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        
        # Bilgi paneli
        weather_name = self.weather_names.get(frame['weather'], frame['weather'])
        info_text = (
            f"Adim: {frame['step']}\n"
            f"Batarya: {frame['battery']:.0f}%\n"
            f"Teslim: {len(frame['delivered'])}/10\n"
            f"Yuklu: {len(frame['loaded']) - len(frame['delivered'])}\n"
            f"Hava: {weather_name}"
        )
        
        self.ax.text(self.env.grid_size + 0.5, 2, info_text,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Aksiyon - temizle
        action_text = frame['action']
        # Emoji ve ozel karakterleri temizle
        action_clean = action_text.encode('ascii', 'ignore').decode('ascii')
        if len(action_clean) > 35:
            action_clean = action_clean[:35] + '...'
        self.ax.set_title(f"DRONE TESLIMAT\n{action_clean}", fontsize=12, fontweight='bold')
        
        # Batarya bar
        battery_ax = self.fig.add_axes([0.15, 0.02, 0.7, 0.03])
        battery_ax.clear()
        battery_pct = frame['battery'] / self.env.max_battery
        battery_color = '#2ECC71' if battery_pct > 0.3 else '#E74C3C'
        battery_ax.barh(0, battery_pct, color=battery_color, height=1)
        battery_ax.barh(0, 1, color='lightgray', height=1, alpha=0.3)
        battery_ax.set_xlim(0, 1)
        battery_ax.set_ylim(-0.5, 0.5)
        battery_ax.axis('off')
        battery_ax.text(0.5, 0, f'BATARYA: {frame["battery"]:.0f}%', ha='center', va='center',
                       fontsize=9, fontweight='bold')
        
        return self.ax,
    
    def animate(self, save_gif=None):
        """Animasyonu baslat ve opsiyonel olarak GIF olarak kaydet
        
        Args:
            save_gif: GIF dosya adi (ornegin 'drone_delivery.gif'). None ise sadece gosterir.
        """
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        plt.subplots_adjust(bottom=0.1, right=0.85)
        
        # Episode simule et
        result = self.collect_episode()
        
        print(f"\nAnimasyon basliyor...")
        print(f"   Adim sayisi: {len(self.history)}")
        print(f"   Teslim: {result['delivered']}/10")
        print(f"   Hava: {self.weather_names.get(self.env.current_weather, self.env.current_weather)}")
        
        # Animasyon
        anim = FuncAnimation(self.fig, self.draw_frame,
                            frames=len(self.history),
                            interval=self.speed * 1000,
                            repeat=True,
                            blit=False)
        
        # GIF olarak kaydet
        if save_gif:
            print(f"\nGIF kaydediliyor: {save_gif}")
            anim.save(save_gif, writer='pillow', fps=1/self.speed)
            print(f"GIF basariyla kaydedildi: {save_gif}")
        
        plt.show()
        return anim
    
    def show_static(self):
        """Statik son durumu goster"""
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        plt.subplots_adjust(bottom=0.1, right=0.85)
        
        result = self.collect_episode()
        self.draw_frame(len(self.history) - 1)
        
        print(f"\nSonuc:")
        print(f"   Teslim: {result['delivered']}/10")
        print(f"   Adim: {result['steps']}")
        print(f"   Sarj: {result['charge_count']}")
        
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Drone Teslimat Gorsellistirme')
    parser.add_argument('--weather', type=str, 
                        choices=['sunny', 'cloudy', 'rainy', 'windy', 'stormy'],
                        help='Hava durumu')
    parser.add_argument('--speed', type=float, default=0.5,
                        help='Animasyon hizi (saniye)')
    parser.add_argument('--static', action='store_true',
                        help='Sadece son durumu goster')
    parser.add_argument('--save-gif', type=str, metavar='DOSYA',
                        help='Animasyonu GIF olarak kaydet (ornek: drone_delivery.gif)')
    args = parser.parse_args()
    
    print("\n" + "="*50)
    print("DRONE TESLIMAT GORSELLISTIRME")
    print("="*50)
    
    # Ortam ve ajan
    env = AdvancedDroneDeliveryEnv(weather=args.weather, dynamic_weather=False)
    agent = QLearningAgent()
    
    # Q-Table yukle
    if not agent.load('q_table_advanced.pkl'):
        print("HATA: Q-Table bulunamadi! Once egitim yapin.")
        return
    
    print(f"Q-Table yuklendi: {len(agent.q_table):,} state")
    weather_name = {
        'sunny': 'Gunesli', 'cloudy': 'Bulutlu', 'rainy': 'Yagmurlu',
        'windy': 'Ruzgarli', 'stormy': 'Firtina'
    }.get(env.current_weather, env.current_weather)
    print(f"Hava: {weather_name}")
    
    # Gorsellestiricisi
    viz = DroneVisualizer(env, agent, speed=args.speed)
    
    if args.static:
        viz.show_static()
    else:
        viz.animate(save_gif=args.save_gif)


if __name__ == "__main__":
    main()
