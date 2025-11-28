import numpy as np
from itertools import permutations
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

class HybridTSPSolver:
    """Klasik TSP algoritması + RL hibrit çözüm"""
    
    def __init__(self, points, depot, battery_capacity=100):
        self.points = np.array(points)
        self.depot = np.array(depot)
        self.battery_capacity = battery_capacity
        self.n_points = len(points)
        
    def calculate_distance_matrix(self):
        """Tüm noktalar arası mesafe matrisi"""
        all_points = np.vstack([self.depot.reshape(1, -1), self.points])
        dist_matrix = cdist(all_points, all_points, metric='euclidean')
        return dist_matrix
    
    def nearest_neighbor(self):
        """En yakın komşu algoritması (hızlı baseline)"""
        dist_matrix = self.calculate_distance_matrix()
        
        current = 0  # Depodan başla
        unvisited = set(range(1, self.n_points + 1))
        route = [0]
        total_distance = 0
        
        while unvisited:
            nearest = min(unvisited, key=lambda x: dist_matrix[current, x])
            total_distance += dist_matrix[current, nearest]
            route.append(nearest)
            current = nearest
            unvisited.remove(nearest)
        
        # Depoya dön
        total_distance += dist_matrix[current, 0]
        route.append(0)
        
        return route, total_distance
    
    def two_opt(self, route):
        """2-opt yerel optimizasyon"""
        dist_matrix = self.calculate_distance_matrix()
        improved = True
        best_route = route[:]
        
        while improved:
            improved = False
            for i in range(1, len(route) - 2):
                for j in range(i + 1, len(route)):
                    if j - i == 1:
                        continue
                    
                    new_route = route[:]
                    new_route[i:j] = reversed(route[i:j])
                    
                    # Mesafe hesapla
                    old_dist = (dist_matrix[route[i-1], route[i]] + 
                               dist_matrix[route[j-1], route[j]])
                    new_dist = (dist_matrix[new_route[i-1], new_route[i]] + 
                               dist_matrix[new_route[j-1], new_route[j]])
                    
                    if new_dist < old_dist:
                        route = new_route
                        improved = True
                        break
                
                if improved:
                    break
        
        # Toplam mesafe
        total_dist = sum(dist_matrix[route[i], route[i+1]] 
                        for i in range(len(route) - 1))
        
        return route, total_dist
    
    def brute_force(self):
        """Brute force (sadece küçük problemler için)"""
        if self.n_points > 10:
            print("⚠️ Brute force sadece ≤10 nokta için önerilir!")
            return None, float('inf')
        
        dist_matrix = self.calculate_distance_matrix()
        delivery_indices = list(range(1, self.n_points + 1))
        
        best_route = None
        best_distance = float('inf')
        
        for perm in permutations(delivery_indices):
            route = [0] + list(perm) + [0]
            distance = sum(dist_matrix[route[i], route[i+1]] 
                          for i in range(len(route) - 1))
            
            if distance < best_distance:
                best_distance = distance
                best_route = route
        
        return best_route, best_distance
    
    def check_battery_feasibility(self, route):
        """Rotanın batarya ile yapılabilir olup olmadığını kontrol et"""
        dist_matrix = self.calculate_distance_matrix()
        current_battery = self.battery_capacity
        
        for i in range(len(route) - 1):
            distance = dist_matrix[route[i], route[i+1]]
            battery_needed = distance * 0.5  # Batarya tüketim katsayısı
            
            if current_battery < battery_needed:
                return False, i  # Hangi adımda başarısız olduğunu döndür
            
            current_battery -= battery_needed
        
        return True, None
    
    def solve_with_method(self, method='nearest_neighbor'):
        """Belirtilen yöntemi kullanarak çöz"""
        if method == 'nearest_neighbor':
            route, distance = self.nearest_neighbor()
        elif method == 'two_opt':
            route, _ = self.nearest_neighbor()
            route, distance = self.two_opt(route)
        elif method == 'brute_force':
            route, distance = self.brute_force()
        else:
            raise ValueError(f"Bilinmeyen yöntem: {method}")
        
        feasible, fail_step = self.check_battery_feasibility(route)
        
        return {
            'route': route,
            'distance': distance,
            'feasible': feasible,
            'fail_step': fail_step,
            'method': method
        }
    
    def visualize_solution(self, solution, title=None):
        """Çözümü görselleştir"""
        route = solution['route']
        
        plt.figure(figsize=(10, 10))
        
        # Teslimat noktaları
        plt.scatter(self.points[:, 0], self.points[:, 1], 
                   c='blue', s=200, marker='o', label='Teslimat Noktaları', zorder=3)
        
        # Depo
        plt.scatter(self.depot[0], self.depot[1], 
                   c='red', s=300, marker='s', label='Depo', zorder=3)
        
        # Rota
        all_points = np.vstack([self.depot.reshape(1, -1), self.points])
        for i in range(len(route) - 1):
            start = all_points[route[i]]
            end = all_points[route[i+1]]
            plt.arrow(start[0], start[1], 
                     end[0] - start[0], end[1] - start[1],
                     head_width=2, head_length=2, fc='green', ec='green',
                     alpha=0.6, zorder=2)
        
        # Nokta numaraları
        for i, point in enumerate(self.points):
            plt.text(point[0], point[1], str(i+1), 
                    fontsize=12, ha='center', va='center', color='white', weight='bold')
        
        plt.text(self.depot[0], self.depot[1], 'D', 
                fontsize=14, ha='center', va='center', color='white', weight='bold')
        
        plt.xlabel('X Koordinatı', fontsize=12)
        plt.ylabel('Y Koordinatı', fontsize=12)
        
        if title:
            plt.title(title, fontsize=14, weight='bold')
        else:
            plt.title(f"{solution['method']} - Mesafe: {solution['distance']:.2f}", 
                     fontsize=14, weight='bold')
        
        plt.legend(loc='upper right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        
        return plt

def compare_methods(points, depot):
    """Farklı yöntemleri karşılaştır"""
    solver = HybridTSPSolver(points, depot)
    
    methods = ['nearest_neighbor', 'two_opt']
    if len(points) <= 8:
        methods.append('brute_force')
    
    results = {}
    
    print("=" * 60)
    print("TSP ÇÖZÜMLERİ KARŞILAŞTIRMASI")
    print("=" * 60)
    
    for method in methods:
        solution = solver.solve_with_method(method)
        results[method] = solution
        
        print(f"\n{method.upper()}:")
        print(f"  Rota: {solution['route']}")
        print(f"  Toplam Mesafe: {solution['distance']:.2f}")
        print(f"  Batarya Uygun: {'✓' if solution['feasible'] else '✗'}")
        if not solution['feasible']:
            print(f"  Başarısız Adım: {solution['fail_step']}")
    
    print("\n" + "=" * 60)
    
    return results

if __name__ == "__main__":
    # Test senaryosu
    np.random.seed(42)
    depot = [50, 50]
    points = np.random.rand(6, 2) * 100
    
    results = compare_methods(points, depot)
    
    # En iyi çözümü görselleştir
    best_method = min(results.keys(), key=lambda k: results[k]['distance'])
    solver = HybridTSPSolver(points, depot)
    solver.visualize_solution(results[best_method], 
                             title=f"En İyi Çözüm: {best_method}")
    plt.savefig('tsp_solution.png', dpi=150, bbox_inches='tight')
    print("\n✓ Görselleştirme kaydedildi: tsp_solution.png")