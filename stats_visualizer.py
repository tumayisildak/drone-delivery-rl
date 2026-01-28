# -*- coding: utf-8 -*-
"""
Drone Teslimat Istatistik Grafikleri
====================================
Egitim ve test performansini grafiklerle gosterir.

Kullanim:
    python stats_visualizer.py              # Tum grafikleri goster
    python stats_visualizer.py --test 100   # 100 test yap ve goster
"""

import matplotlib.pyplot as plt
import numpy as np
import argparse
import pickle
from collections import defaultdict

from drone_delivery_advanced import (
    AdvancedDroneDeliveryEnv, 
    QLearningAgent, 
    WEATHER_CONDITIONS
)


def run_tests(agent, env, num_tests=100):
    """Coklu test yap ve istatistikleri topla"""
    
    results = {
        'success': [],
        'rewards': [],
        'steps': [],
        'battery_final': [],
        'charge_count': [],
        'weather': [],
        'delivered': []
    }
    
    weather_results = {w: {'success': 0, 'count': 0, 'rewards': []} for w in WEATHER_CONDITIONS}
    
    for i in range(num_tests):
        state = env.reset()
        weather = env.current_weather
        total_reward = 0
        done = False
        
        while not done:
            valid_actions = env._get_valid_actions()
            action = agent.get_action(state, valid_actions, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
        
        success = info['delivered'] == env.num_cargos
        
        results['success'].append(1 if success else 0)
        results['rewards'].append(total_reward)
        results['steps'].append(info['steps'])
        results['battery_final'].append(info['battery'])
        results['charge_count'].append(info['charge_count'])
        results['weather'].append(weather)
        results['delivered'].append(info['delivered'])
        
        weather_results[weather]['count'] += 1
        weather_results[weather]['rewards'].append(total_reward)
        if success:
            weather_results[weather]['success'] += 1
    
    return results, weather_results


def plot_weather_performance(weather_results, ax):
    """Hava durumuna gore basari grafigi"""
    weathers = list(WEATHER_CONDITIONS.keys())
    success_rates = []
    colors = ['#F1C40F', '#BDC3C7', '#3498DB', '#1ABC9C', '#8E44AD']
    
    for w in weathers:
        if weather_results[w]['count'] > 0:
            rate = weather_results[w]['success'] / weather_results[w]['count'] * 100
        else:
            rate = 0
        success_rates.append(rate)
    
    weather_names = ['Gunesli', 'Bulutlu', 'Yagmurlu', 'Ruzgarli', 'Firtina']
    bars = ax.bar(weather_names, success_rates, color=colors, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('Basari Orani (%)', fontsize=11)
    ax.set_title('Hava Durumuna Gore Basari', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 110)
    
    # Degerler
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{rate:.0f}%', ha='center', va='bottom', fontweight='bold')
    
    ax.axhline(y=80, color='green', linestyle='--', alpha=0.7, label='Hedef: %80')
    ax.legend()


def plot_reward_distribution(results, ax):
    """Odul dagilimi histogrami"""
    rewards = results['rewards']
    
    ax.hist(rewards, bins=20, color='#3498DB', edgecolor='black', alpha=0.7)
    ax.axvline(x=np.mean(rewards), color='red', linestyle='--', linewidth=2, 
               label=f'Ortalama: {np.mean(rewards):.1f}')
    ax.axvline(x=np.median(rewards), color='orange', linestyle='--', linewidth=2,
               label=f'Medyan: {np.median(rewards):.1f}')
    
    ax.set_xlabel('Toplam Odul', fontsize=11)
    ax.set_ylabel('Frekans', fontsize=11)
    ax.set_title('Odul Dagilimi', fontsize=12, fontweight='bold')
    ax.legend()


def plot_steps_distribution(results, ax):
    """Adim sayisi dagilimi"""
    steps = results['steps']
    
    ax.hist(steps, bins=15, color='#2ECC71', edgecolor='black', alpha=0.7)
    ax.axvline(x=np.mean(steps), color='red', linestyle='--', linewidth=2,
               label=f'Ortalama: {np.mean(steps):.1f}')
    
    ax.set_xlabel('Adim Sayisi', fontsize=11)
    ax.set_ylabel('Frekans', fontsize=11)
    ax.set_title('Teslimat Adim Sayisi Dagilimi', fontsize=12, fontweight='bold')
    ax.legend()


def plot_battery_usage(results, ax):
    """Batarya kullanimi"""
    battery = results['battery_final']
    charge = results['charge_count']
    
    # Scatter plot
    scatter = ax.scatter(charge, battery, c=results['success'], 
                         cmap='RdYlGn', s=50, alpha=0.6, edgecolors='black')
    
    ax.set_xlabel('Sarj Sayisi', fontsize=11)
    ax.set_ylabel('Final Batarya (%)', fontsize=11)
    ax.set_title('Batarya Kullanimi vs Sarj', fontsize=12, fontweight='bold')
    
    # Renk aciklamasi
    ax.scatter([], [], c='green', s=50, label='Basarili')
    ax.scatter([], [], c='red', s=50, label='Basarisiz')
    ax.legend()


def plot_delivery_success(results, ax):
    """Teslimat basari pasta grafigi"""
    success_count = sum(results['success'])
    fail_count = len(results['success']) - success_count
    
    labels = ['Basarili', 'Basarisiz']
    sizes = [success_count, fail_count]
    colors = ['#2ECC71', '#E74C3C']
    explode = (0.05, 0)
    
    if fail_count == 0:
        sizes = [success_count]
        labels = ['Basarili']
        colors = ['#2ECC71']
        explode = (0,)
    
    ax.pie(sizes, labels=labels, colors=colors, explode=explode,
           autopct='%1.1f%%', startangle=90, 
           textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax.set_title(f'Genel Basari ({success_count}/{len(results["success"])})', 
                 fontsize=12, fontweight='bold')


def plot_weather_rewards(weather_results, ax):
    """Hava durumuna gore ortalama odul"""
    weathers = list(WEATHER_CONDITIONS.keys())
    avg_rewards = []
    colors = ['#F1C40F', '#BDC3C7', '#3498DB', '#1ABC9C', '#8E44AD']
    
    for w in weathers:
        if weather_results[w]['rewards']:
            avg = np.mean(weather_results[w]['rewards'])
        else:
            avg = 0
        avg_rewards.append(avg)
    
    weather_names = ['Gunesli', 'Bulutlu', 'Yagmurlu', 'Ruzgarli', 'Firtina']
    bars = ax.bar(weather_names, avg_rewards, color=colors, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('Ortalama Odul', fontsize=11)
    ax.set_title('Hava Durumuna Gore Odul', fontsize=12, fontweight='bold')
    
    for bar, reward in zip(bars, avg_rewards):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{reward:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')


def create_summary_stats(results, weather_results):
    """Ozet istatistikler"""
    summary = {
        'total_tests': len(results['success']),
        'success_rate': np.mean(results['success']) * 100,
        'avg_reward': np.mean(results['rewards']),
        'avg_steps': np.mean(results['steps']),
        'avg_charge': np.mean(results['charge_count']),
        'avg_battery': np.mean(results['battery_final'])
    }
    
    print("\n" + "="*60)
    print("PERFORMANS OZETI")
    print("="*60)
    print(f"  Toplam Test: {summary['total_tests']}")
    print(f"  Basari Orani: %{summary['success_rate']:.1f}")
    print(f"  Ortalama Odul: {summary['avg_reward']:.1f}")
    print(f"  Ortalama Adim: {summary['avg_steps']:.1f}")
    print(f"  Ortalama Sarj: {summary['avg_charge']:.1f}")
    print(f"  Ortalama Final Batarya: {summary['avg_battery']:.1f}%")
    print("-"*60)
    print("Hava Durumu Bazli:")
    for w in WEATHER_CONDITIONS:
        if weather_results[w]['count'] > 0:
            rate = weather_results[w]['success'] / weather_results[w]['count'] * 100
            name = {'sunny': 'Gunesli', 'cloudy': 'Bulutlu', 'rainy': 'Yagmurlu',
                   'windy': 'Ruzgarli', 'stormy': 'Firtina'}[w]
            print(f"  {name}: %{rate:.0f} ({weather_results[w]['success']}/{weather_results[w]['count']})")
    print("="*60)
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='Drone Teslimat Istatistik Grafikleri')
    parser.add_argument('--test', type=int, default=100, help='Test sayisi')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("DRONE TESLIMAT ISTATISTIK GRAFIKLERI")
    print("="*60)
    
    # Ortam ve ajan
    env = AdvancedDroneDeliveryEnv(weather=None, dynamic_weather=True)
    agent = QLearningAgent()
    
    # Q-Table yukle
    if not agent.load('q_table_advanced.pkl'):
        print("HATA: Q-Table bulunamadi! Once egitim yapin.")
        return
    
    print(f"Q-Table: {len(agent.q_table):,} state")
    print(f"Test sayisi: {args.test}")
    print("Testler yapiliyor...")
    
    # Testleri calistir
    results, weather_results = run_tests(agent, env, num_tests=args.test)
    
    # Ozet
    summary = create_summary_stats(results, weather_results)
    
    # Grafikleri olustur
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('DRONE TESLIMAT PERFORMANS RAPORU', fontsize=16, fontweight='bold')
    
    # 6 grafik: 2x3 grid
    ax1 = fig.add_subplot(2, 3, 1)
    plot_delivery_success(results, ax1)
    
    ax2 = fig.add_subplot(2, 3, 2)
    plot_weather_performance(weather_results, ax2)
    
    ax3 = fig.add_subplot(2, 3, 3)
    plot_weather_rewards(weather_results, ax3)
    
    ax4 = fig.add_subplot(2, 3, 4)
    plot_reward_distribution(results, ax4)
    
    ax5 = fig.add_subplot(2, 3, 5)
    plot_steps_distribution(results, ax5)
    
    ax6 = fig.add_subplot(2, 3, 6)
    plot_battery_usage(results, ax6)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('performance_report.png', dpi=150, bbox_inches='tight')
    print("\nGrafik kaydedildi: performance_report.png")
    
    plt.show()


if __name__ == "__main__":
    main()
