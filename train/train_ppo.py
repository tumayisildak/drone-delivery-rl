import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from envs.drone_env import DroneDeliveryEnv
import numpy as np

def train_ppo(total_timesteps=500000, save_path="models/ppo_drone"):
    """PPO algoritması ile drone modelini eğit"""
    
    # Vektörize edilmiş ortam (paralel eğitim için)
    env = make_vec_env(DroneDeliveryEnv, n_envs=4, env_kwargs={
        'num_delivery_points': 5,
        'max_battery': 100,
        'city_size': 100
    })
    
    # Değerlendirme ortamı
    eval_env = make_vec_env(DroneDeliveryEnv, n_envs=1, env_kwargs={
        'num_delivery_points': 5,
        'max_battery': 100,
        'city_size': 100
    })
    
    # Callback'ler
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./logs/best_model',
        log_path='./logs/results',
        eval_freq=10000,
        deterministic=True,
        render=False,
        n_eval_episodes=10
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path='./logs/checkpoints/',
        name_prefix='ppo_drone'
    )
    
    # PPO modeli
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log="./logs/tensorboard/"
    )
    
    print("Eğitim başlıyor...")
    print(f"Toplam timestep: {total_timesteps}")
    print(f"Paralel ortam sayısı: 4")
    
    # Eğitim
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Modeli kaydet
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Model kaydedildi: {save_path}")
    
    return model

def test_trained_model(model_path="models/ppo_drone", n_episodes=5):
    """Eğitilmiş modeli test et"""
    
    env = DroneDeliveryEnv(num_delivery_points=5)
    model = PPO.load(model_path)
    
    episode_rewards = []
    success_count = 0
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        print(f"\n--- Episode {episode + 1} ---")
        
        while not done and steps < 200:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            steps += 1
            
            if steps % 20 == 0:
                print(f"Step {steps}: Battery={info['battery']:.1f}, "
                      f"Delivered={info['packages_delivered']}")
        
        episode_rewards.append(episode_reward)
        if info['packages_delivered'] == 5:
            success_count += 1
        
        print(f"Episode bitti: Reward={episode_reward:.2f}, "
              f"Delivered={info['packages_delivered']}/5, Steps={steps}")
    
    print(f"\n=== Test Sonuçları ===")
    print(f"Ortalama Reward: {np.mean(episode_rewards):.2f}")
    print(f"Başarı Oranı: {success_count}/{n_episodes} ({100*success_count/n_episodes:.1f}%)")
    
    return episode_rewards

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])
    parser.add_argument('--timesteps', type=int, default=500000)
    parser.add_argument('--model_path', type=str, default='models/ppo_drone')
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_ppo(total_timesteps=args.timesteps, save_path=args.model_path)
    else:
        test_trained_model(model_path=args.model_path)