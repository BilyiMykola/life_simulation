"""
Симуляція простого харчового ланцюгу з нейронними мережами та еволюцією.

Компоненти:
- Рослини: нерухоме джерело їжі
- Травоїдні: агенти з нейронною мережею, їдять рослини
- Хижаки: агенти з нейронною мережею, їдять травоїдних

Кожен агент має:
- 12 сенсорів (фронт/ліво/право/близькість × 3 типи об'єктів)
- 4 можливі дії (повернути ліво/право, рухатись, їсти)
- Нейронна мережа "переможець отримує все"
- Здатність до відтворення при 90% енергії
- Мутація ваг при відтворенні (еволюція Ламарка)
"""

import numpy as np
import random
import csv
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
from matplotlib.widgets import Button, TextBox, Slider
from collections import defaultdict
import copy

# =============================================================================
# ПАРАМЕТРИ СИМУЛЯЦІЇ
# =============================================================================
GRID_SIZE = 10          # розмір сітки (n×n)
SIMULATION_DAYS = 50   # кількість днів симуляції

# Початкова кількість
INITIAL_PLANTS = 60
INITIAL_HERBIVORES = 5
INITIAL_PREDATORS = 5

# Енергетичні параметри
INITIAL_ENERGY = 20.0
MAX_ENERGY_MULTIPLIER = 1.2  # MAX_ENERGY = INITIAL_ENERGY * цей коефіцієнт
MAX_ENERGY = INITIAL_ENERGY * MAX_ENERGY_MULTIPLIER
METABOLISM_HERBIVORE = 2.0   # травоїдні втрачають 2 одиниці/день
METABOLISM_PREDATOR = 1.0    # хижаки втрачають 1 одиницю/день
ENERGY_FROM_PLANT = 2.0     # енергія від рослини
ENERGY_FROM_HERBIVORE = 4.0 # енергія від травоїдного
REPRODUCTION_THRESHOLD = 0.9  # 90% від MAX_ENERGY для відтворення
PLANT_REGROW_DELAY = 3  # Затримка в днях для відновлення рослин після поїдання

# Параметри мутації
MUTATION_RATE = 0.1      # ймовірність мутації кожної ваги
MUTATION_STRENGTH = 0.5  # сила мутації (стандартне відхилення)

# Параметри лісу (де ростуть рослини)
FOREST_RATIO = 0.866  # √0.75 ≈ 86.6% від сітки
forest_size = int(GRID_SIZE * FOREST_RATIO)
forest_start = (GRID_SIZE - forest_size) // 2 + 1
forest_end = forest_start + forest_size - 1

# Напрямки: 0=Північ, 1=Схід, 2=Південь, 3=Захід
DIRECTIONS = {
    0: (0, 1),   # Північ: y+1
    1: (1, 0),   # Схід: x+1
    2: (0, -1),  # Південь: y-1
    3: (-1, 0)   # Захід: x-1
}

SEED = None  # None для випадкової симуляції, або число для відтворюваності
if SEED is not None:
    random.seed(SEED)
    np.random.seed(SEED)

# =============================================================================
# ДОПОМІЖНІ ФУНКЦІЇ
# =============================================================================
def wrap_pos(x, y):
    """Тороїдна сітка: вихід за межі з'являється з іншого боку."""
    return ((x - 1) % GRID_SIZE) + 1, ((y - 1) % GRID_SIZE) + 1

def random_forest_cell():
    """Випадкова позиція в межах лісу."""
    return (random.randint(forest_start, forest_end),
            random.randint(forest_start, forest_end))

def random_cell():
    """Випадкова позиція на всій сітці."""
    return (random.randint(1, GRID_SIZE), random.randint(1, GRID_SIZE))

def turn_left(direction):
    """Поворот наліво (проти годинникової стрілки)."""
    return (direction - 1) % 4

def turn_right(direction):
    """Поворот направо (за годинниковою стрілкою)."""
    return (direction + 1) % 4

def get_front_cells(x, y, direction):
    """Отримати 5 клітинок попереду агента (фронт)."""
    dx, dy = DIRECTIONS[direction]
    cells = []
    # Центральна лінія (3 клітинки вперед)
    for i in range(1, 4):
        cells.append(wrap_pos(x + dx*i, y + dy*i))
    # Бокові клітинки на відстані 1 і 2
    if direction in [0, 2]:  # Північ або Південь
        cells.append(wrap_pos(x - 1, y + dy))
        cells.append(wrap_pos(x + 1, y + dy))
    else:  # Схід або Захід
        cells.append(wrap_pos(x + dx, y - 1))
        cells.append(wrap_pos(x + dx, y + 1))
    return cells

def get_left_cells(x, y, direction):
    """Отримати клітинки зліва від агента."""
    left_dir = turn_left(direction)
    dx, dy = DIRECTIONS[left_dir]
    cells = []
    for i in range(1, 3):
        cells.append(wrap_pos(x + dx*i, y + dy*i))
    return cells

def get_right_cells(x, y, direction):
    """Отримати клітинки справа від агента."""
    right_dir = turn_right(direction)
    dx, dy = DIRECTIONS[right_dir]
    cells = []
    for i in range(1, 3):
        cells.append(wrap_pos(x + dx*i, y + dy*i))
    return cells

def get_proximity_cells(x, y):
    """Отримати сусідні клітинки (область близькості, 8 сусідів) для сенсорів."""
    cells = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx != 0 or dy != 0:
                cells.append(wrap_pos(x + dx, y + dy))
    return cells

def get_eating_cells(x, y, direction):
    """Отримати клітинки для з'їдання (попереду, зліва, справа, діагоналі попереду)."""
    cells = []
    # Попереду
    front_dx, front_dy = DIRECTIONS[direction]
    cells.append(wrap_pos(x + front_dx, y + front_dy))
    # Зліва
    left_dir = (direction - 1) % 4
    left_dx, left_dy = DIRECTIONS[left_dir]
    cells.append(wrap_pos(x + left_dx, y + left_dy))
    # Справа
    right_dir = (direction + 1) % 4
    right_dx, right_dy = DIRECTIONS[right_dir]
    cells.append(wrap_pos(x + right_dx, y + right_dy))
    # Діагональ попереду-зліва
    cells.append(wrap_pos(x + front_dx + left_dx, y + front_dy + left_dy))
    # Діагональ попереду-справа
    cells.append(wrap_pos(x + front_dx + right_dx, y + front_dy + right_dy))
    return cells

# =============================================================================
# КЛАС АГЕНТА
# =============================================================================
class Agent:
    """
    Агент (травоїдний або хижак) з нейронною мережею.
    
    Сенсори (12 входів):
        u0: травоїдні на фронті
        u1: хижаки на фронті
        u2: рослини на фронті
        u3: травоїдні зліва
        u4: хижаки зліва
        u5: рослини зліва
        u6: травоїдні справа
        u7: хижаки справа
        u8: рослини справа
        u9: травоїдні в близькості
        u10: хижаки в близькості
        u11: рослини в близькості
    
    Виходи (4 дії):
        o0: повернути ліворуч
        o1: повернути праворуч
        o2: рухатись вперед
        o3: їсти
    """
    
    # Кількість входів та виходів нейронної мережі
    NUM_INPUTS = 12
    NUM_OUTPUTS = 4
    
    # Лічильники для унікальних ID
    _next_herbivore_id = 1
    _next_predator_id = 1
    
    def __init__(self, agent_type, x=None, y=None, direction=None, weights=None, biases=None, agent_id=None):
        """
        Створити агента.
        
        agent_type: 'herbivore' або 'predator'
        """
        self.agent_type = agent_type
        
        # Присвоєння унікального ID
        if agent_id is not None:
            self.id = agent_id
        elif agent_type == 'herbivore':
            self.id = Agent._next_herbivore_id
            Agent._next_herbivore_id += 1
        else:
            self.id = Agent._next_predator_id
            Agent._next_predator_id += 1
        
        self.x, self.y = (x, y) if x and y else random_cell()
        self.direction = direction if direction is not None else random.randint(0, 3)
        self.energy = INITIAL_ENERGY
        self.age = 0
        self.alive = True
        self.last_action = -1  # Остання виконана дія (-1 = ще не було, -2 = щойно народжений)
        self.last_eaten_pos = None  # Позиція останньої з'їденої їжі
        self.parent_id = None  # ID батька (для новонароджених)
        
        # Назви дій для відображення
        self.ACTION_NAMES = ['←', '→', '↑', 'X']  # ліво, право, рух, їсти
        
        # Ініціалізація нейронної мережі
        if weights is None:
            # Випадкові початкові ваги: матриця [NUM_INPUTS × NUM_OUTPUTS]
            self.weights = np.random.randn(self.NUM_INPUTS, self.NUM_OUTPUTS) * 0.5
        else:
            self.weights = weights.copy()
            
        if biases is None:
            # Випадкові початкові зсуви
            self.biases = np.random.randn(self.NUM_OUTPUTS) * 0.5
        else:
            self.biases = biases.copy()
    
    def get_sensors(self, plants_set, herbivores_map, predators_map):
        """
        Отримати значення 12 сенсорів.
        
        Повертає масив [u0, u1, ..., u11]
        """
        sensors = np.zeros(self.NUM_INPUTS)
        
        # Клітинки для кожної області
        front_cells = get_front_cells(self.x, self.y, self.direction)
        left_cells = get_left_cells(self.x, self.y, self.direction)
        right_cells = get_right_cells(self.x, self.y, self.direction)
        proximity_cells = get_proximity_cells(self.x, self.y)
        
        # Фронт
        for cell in front_cells:
            if cell in herbivores_map:
                sensors[0] += len(herbivores_map[cell])
            if cell in predators_map:
                sensors[1] += len(predators_map[cell])
            if cell in plants_set:
                sensors[2] += 1
        
        # Ліворуч
        for cell in left_cells:
            if cell in herbivores_map:
                sensors[3] += len(herbivores_map[cell])
            if cell in predators_map:
                sensors[4] += len(predators_map[cell])
            if cell in plants_set:
                sensors[5] += 1
        
        # Праворуч
        for cell in right_cells:
            if cell in herbivores_map:
                sensors[6] += len(herbivores_map[cell])
            if cell in predators_map:
                sensors[7] += len(predators_map[cell])
            if cell in plants_set:
                sensors[8] += 1
        
        # Близькість (включаючи поточну клітинку для їжі)
        proximity_with_self = proximity_cells + [(self.x, self.y)]
        for cell in proximity_with_self:
            if cell in herbivores_map:
                # Не рахувати себе
                count = len(herbivores_map[cell])
                if cell == (self.x, self.y) and self.agent_type == 'herbivore':
                    count -= 1
                sensors[9] += count
            if cell in predators_map:
                count = len(predators_map[cell])
                if cell == (self.x, self.y) and self.agent_type == 'predator':
                    count -= 1
                sensors[10] += count
            if cell in plants_set:
                sensors[11] += 1
        
        return sensors
    
    def think(self, sensors):
        """
        Нейронна мережа: обчислити виходи на основі сенсорів.
        
        Формула: o_j = sum(u_i * w_ij) + b_j
        """
        outputs = np.dot(sensors, self.weights) + self.biases
        return outputs
    
    def choose_action(self, outputs):
        """
        Вибрати дію за принципом "переможець отримує все".
        Повертає індекс дії з найбільшим значенням.
        """
        return np.argmax(outputs)
    
    def execute_action(self, action, plants_set, herbivores_map, predators_map, plants_list, current_day=0, regrow_queue=None):
        """
        Виконати обрану дію.
        
        action: 0=ліворуч, 1=праворуч, 2=рухатись, 3=їсти
        """
        self.last_action = action  # Зберігаємо останню дію
        
        if action == 0:
            # Повернути ліворуч
            self.direction = turn_left(self.direction)
        elif action == 1:
            # Повернути праворуч
            self.direction = turn_right(self.direction)
        elif action == 2:
            # Рухатись вперед
            dx, dy = DIRECTIONS[self.direction]
            self.x, self.y = wrap_pos(self.x + dx, self.y + dy)
        elif action == 3:
            # Їсти
            self._eat(plants_set, herbivores_map, predators_map, plants_list, current_day, regrow_queue)
    
    def _eat(self, plants_set, herbivores_map, predators_map, plants_list, current_day=0, regrow_queue=None):
        """Спробувати з'їсти об'єкт у клітинці близькості (попереду, зліва, справа)."""
        pos = (self.x, self.y)
        # Область близькості: поточна клітинка + попереду, зліва, справа
        eating_cells = get_eating_cells(self.x, self.y, self.direction)
        proximity = [pos] + eating_cells
        self.last_eaten_pos = None  # Скидаємо попередню позицію
        
        if self.agent_type == 'herbivore':
            # Травоїдні їдять рослини
            for cell in proximity:
                if cell in plants_set:
                    # Зберігаємо позицію з'їденої рослини
                    self.last_eaten_pos = cell
                    # З'їсти рослину
                    plants_set.remove(cell)
                    # Знайти і видалити з plants_list
                    for i, plant_pos in enumerate(plants_list):
                        if tuple(plant_pos) == cell:
                            plants_list.pop(i)
                            break
                    # Відновлення рослини
                    if PLANT_REGROW_DELAY == 0:
                        # Миттєве відновлення в новому місці
                        new_pos = random_forest_cell()
                        attempts = 0
                        while new_pos in plants_set and attempts < 100:
                            new_pos = random_forest_cell()
                            attempts += 1
                        if new_pos not in plants_set:
                            plants_list.append(list(new_pos))
                            plants_set.add(new_pos)
                    elif regrow_queue is not None and PLANT_REGROW_DELAY > 0:
                        # Додати в чергу на відновлення
                        regrow_day = current_day + PLANT_REGROW_DELAY
                        regrow_queue.append((regrow_day, cell))
                    # Додаємо енергію від з'їденої рослини
                    self.energy += ENERGY_FROM_PLANT
                    self.energy = min(self.energy, MAX_ENERGY)
                    return True
        
        elif self.agent_type == 'predator':
            # Хижаки їдять травоїдних
            for cell in proximity:
                if cell in herbivores_map and len(herbivores_map[cell]) > 0:
                    # Зберігаємо позицію з'їденого травоїдного
                    self.last_eaten_pos = cell
                    # З'їсти травоїдного
                    victim = herbivores_map[cell][0]
                    victim.alive = False
                    victim.energy = 0
                    self.energy += ENERGY_FROM_HERBIVORE
                    self.energy = min(self.energy, MAX_ENERGY)
                    return True
        
        return False
    
    def apply_metabolism(self):
        """Застосувати метаболізм (витрати енергії за день)."""
        if self.agent_type == 'herbivore':
            self.energy -= METABOLISM_HERBIVORE
        else:
            self.energy -= METABOLISM_PREDATOR
        
        if self.energy <= 0:
            self.alive = False
    
    def can_reproduce(self):
        """Перевірити, чи агент може розмножуватись (енергія >= 90%)."""
        return self.energy >= MAX_ENERGY * REPRODUCTION_THRESHOLD
    
    def reproduce(self):
        """
        Створити потомка з мутованою нейронною мережею.
        Енергія ділиться навпіл між батьком і дитиною.
        """
        if not self.can_reproduce():
            return None
        
        # Ділимо енергію
        self.energy /= 2
        
        # Мутуємо ваги
        new_weights = self.weights.copy()
        new_biases = self.biases.copy()
        
        # Мутація ваг
        for i in range(self.NUM_INPUTS):
            for j in range(self.NUM_OUTPUTS):
                if random.random() < MUTATION_RATE:
                    new_weights[i, j] += np.random.randn() * MUTATION_STRENGTH
        
        # Мутація зсувів
        for j in range(self.NUM_OUTPUTS):
            if random.random() < MUTATION_RATE:
                new_biases[j] += np.random.randn() * MUTATION_STRENGTH
        
        # Створюємо дитину поруч з батьком
        child_x, child_y = wrap_pos(self.x + random.randint(-1, 1), 
                                     self.y + random.randint(-1, 1))
        
        child = Agent(
            agent_type=self.agent_type,
            x=child_x,
            y=child_y,
            direction=random.randint(0, 3),
            weights=new_weights,
            biases=new_biases
        )
        child.energy = self.energy  # Дитина отримує половину енергії батька
        child.last_action = -2  # Позначка: щойно народжений
        child.parent_id = self.id  # Запам'ятовуємо ID батька
        
        return child
    
    def update_age(self):
        """Збільшити вік агента."""
        if self.alive:
            self.age += 1

# =============================================================================
# СИМУЛЯЦІЯ
# =============================================================================
class Simulation:
    def __init__(self):
        # Рослини: список позицій [x, y] - кожна в унікальній клітинці
        plants_set = set()
        # Максимальна кількість рослин = площа лісу
        max_plants = forest_size * forest_size
        target_plants = min(INITIAL_PLANTS, max_plants)
        
        attempts = 0
        max_attempts = target_plants * 10  # Захист від нескінченного циклу
        while len(plants_set) < target_plants and attempts < max_attempts:
            pos = random_forest_cell()
            if pos not in plants_set:
                plants_set.add(pos)
            attempts += 1
        
        if len(plants_set) < INITIAL_PLANTS:
            print(f"⚠️ Увага: створено тільки {len(plants_set)} рослин (макс. площа лісу: {max_plants})")
        
        self.plants = [list(pos) for pos in plants_set]
        
        # Черга з'їдених рослин для відновлення: [(день_відновлення, позиція), ...]
        self.plants_regrow_queue = []
        
        # Травоїдні та хижаки
        self.herbivores = [Agent('herbivore') for _ in range(INITIAL_HERBIVORES)]
        self.predators = [Agent('predator') for _ in range(INITIAL_PREDATORS)]
        
        # Історія для візуалізації
        self.history = []
        self.logs = []
        
        # Статистика
        self.total_births_herb = 0
        self.total_births_pred = 0
        self.total_deaths_herb = 0
        self.total_deaths_pred = 0
    
    def build_maps(self):
        """Побудувати карти позицій для швидкого пошуку."""
        plants_set = set(tuple(p) for p in self.plants)
        
        herbivores_map = defaultdict(list)
        for h in self.herbivores:
            if h.alive:
                herbivores_map[(h.x, h.y)].append(h)
        
        predators_map = defaultdict(list)
        for p in self.predators:
            if p.alive:
                predators_map[(p.x, p.y)].append(p)
        
        return plants_set, herbivores_map, predators_map
    
    def save_state(self, day):
        """Зберегти поточний стан для візуалізації."""
        # Збираємо позиції з'їденої їжі
        eaten_plants = []  # Позиції з'їдених рослин
        eaten_herbivores = []  # Позиції з'їдених травоїдних
        
        for h in self.herbivores:
            if h.alive and h.last_eaten_pos:
                eaten_plants.append(h.last_eaten_pos)
        
        for p in self.predators:
            if p.alive and p.last_eaten_pos:
                eaten_herbivores.append(p.last_eaten_pos)
        
        state = {
            'day': day,
            'plants': [p.copy() for p in self.plants],
            'herbivores': [(h.x, h.y, h.direction, h.energy, h.alive, h.last_action, h.id, h.parent_id) for h in self.herbivores],
            'predators': [(p.x, p.y, p.direction, p.energy, p.alive, p.last_action, p.id, p.parent_id) for p in self.predators],
            'alive_herb': sum(1 for h in self.herbivores if h.alive),
            'alive_pred': sum(1 for p in self.predators if p.alive),
            'eaten_plants': eaten_plants,
            'eaten_herbivores': eaten_herbivores
        }
        self.history.append(state)
    
    def run_day(self, day):
        """Виконати один день симуляції."""
        plants_set, herbivores_map, predators_map = self.build_maps()
        
        # Відновити рослини з черги
        new_queue = []
        for regrow_day, pos in self.plants_regrow_queue:
            if regrow_day <= day:
                # Час відновити рослину
                if pos not in plants_set:
                    # Знайти унікальну позицію для нової рослини
                    new_pos = random_forest_cell()
                    attempts = 0
                    while new_pos in plants_set and attempts < 100:
                        new_pos = random_forest_cell()
                        attempts += 1
                    if new_pos not in plants_set:
                        self.plants.append(list(new_pos))
                        plants_set.add(new_pos)
            else:
                # Ще не час
                new_queue.append((regrow_day, pos))
        self.plants_regrow_queue = new_queue
        
        births_herb = 0
        births_pred = 0
        deaths_herb = 0
        deaths_pred = 0
        
        # Скидаємо позиції з'їденої їжі з попереднього дня
        for h in self.herbivores:
            h.last_eaten_pos = None
        for p in self.predators:
            p.last_eaten_pos = None
        
        # Крок травоїдних
        new_herbivores = []
        for herb in self.herbivores:
            if not herb.alive:
                continue

            # Отримати сенсори
            sensors = herb.get_sensors(plants_set, herbivores_map, predators_map)
            
            # Нейронна мережа
            outputs = herb.think(sensors)
            
            # Вибрати та виконати дію
            action = herb.choose_action(outputs)
            
            # Оновити карту перед виконанням дії
            old_pos = (herb.x, herb.y)
            herb.execute_action(action, plants_set, herbivores_map, predators_map, self.plants, day, self.plants_regrow_queue)
            new_pos = (herb.x, herb.y)
            
            # Оновити карту позицій
            if old_pos != new_pos and old_pos in herbivores_map:
                if herb in herbivores_map[old_pos]:
                    herbivores_map[old_pos].remove(herb)
                herbivores_map[new_pos].append(herb)
            
            # Відтворення
            if herb.can_reproduce():
                child = herb.reproduce()
                if child:
                    new_herbivores.append(child)
                    births_herb += 1
            
            herb.update_age()
        
        self.herbivores.extend(new_herbivores)
        
        # Оновити карти перед кроком хижаків
        plants_set, herbivores_map, predators_map = self.build_maps()
        
        # Крок хижаків
        new_predators = []
        for pred in self.predators:
            if not pred.alive:
                continue

            # Отримати сенсори
            sensors = pred.get_sensors(plants_set, herbivores_map, predators_map)
            
            # Нейронна мережа
            outputs = pred.think(sensors)
            
            # Вибрати та виконати дію
            action = pred.choose_action(outputs)
            
            # Оновити карту перед виконанням дії
            old_pos = (pred.x, pred.y)
            pred.execute_action(action, plants_set, herbivores_map, predators_map, self.plants, day, self.plants_regrow_queue)
            new_pos = (pred.x, pred.y)
            
            # Оновити карту позицій
            if old_pos != new_pos and old_pos in predators_map:
                if pred in predators_map[old_pos]:
                    predators_map[old_pos].remove(pred)
                predators_map[new_pos].append(pred)
            
            # Оновити карту травоїдних (деякі могли бути з'їдені)
            herbivores_map = defaultdict(list)
            for h in self.herbivores:
                if h.alive:
                    herbivores_map[(h.x, h.y)].append(h)
            
            # Відтворення
            if pred.can_reproduce():
                child = pred.reproduce()
                if child:
                    new_predators.append(child)
                    births_pred += 1
            
            pred.update_age()
        
        self.predators.extend(new_predators)
        
        # Застосувати метаболізм в кінці дня
        for herb in self.herbivores:
            if herb.alive:
                herb.apply_metabolism()
                if not herb.alive:
                    deaths_herb += 1
        
        for pred in self.predators:
            if pred.alive:
                pred.apply_metabolism()
                if not pred.alive:
                    deaths_pred += 1
        
        # Підрахувати смерті від хижаків
        deaths_herb += sum(1 for h in self.herbivores if not h.alive) - deaths_herb
        
        # Оновити загальну статистику
        self.total_births_herb += births_herb
        self.total_births_pred += births_pred
        self.total_deaths_herb += deaths_herb
        self.total_deaths_pred += deaths_pred
        
        # Зберегти лог
        alive_herb = sum(1 for h in self.herbivores if h.alive)
        alive_pred = sum(1 for p in self.predators if p.alive)
        
        self.logs.append({
            'day': day,
            'alive_herb': alive_herb,
            'alive_pred': alive_pred,
            'births_herb': births_herb,
            'births_pred': births_pred,
            'deaths_herb': deaths_herb,
            'deaths_pred': deaths_pred,
            'total_herb': len(self.herbivores),
            'total_pred': len(self.predators)
        })
        
        return alive_herb, alive_pred
    
    def run(self, days=SIMULATION_DAYS):
        """Запустити симуляцію на вказану кількість днів."""
        print("=" * 60)
        print("СИМУЛЯЦІЯ ХАРЧОВОГО ЛАНЦЮГУ З НЕЙРОННИМИ МЕРЕЖАМИ")
        print("=" * 60)
        print(f"Розмір сітки: {GRID_SIZE}×{GRID_SIZE}")
        print(f"Рослин: {INITIAL_PLANTS}, Травоїдних: {INITIAL_HERBIVORES}, Хижаків: {INITIAL_PREDATORS}")
        print(f"Метаболізм: травоїдні={METABOLISM_HERBIVORE}, хижаки={METABOLISM_PREDATOR}")
        print("=" * 60)
        
        # Зберегти початковий стан
        self.save_state(0)
        
        for day in range(1, days + 1):
            alive_herb, alive_pred = self.run_day(day)
            self.save_state(day)
            
            # Вивід прогресу
            if day % 10 == 0 or day == 1 or day == days:
                print(f"День {day:3d}/{days}: Травоїдних={alive_herb:4d}, Хижаків={alive_pred:4d}")
            
            # Перевірка на вимирання
            if alive_herb == 0 and alive_pred == 0:
                print(f"\n⚠️ Всі агенти вимерли на день {day}")
                break
        
        print("\n" + "=" * 60)
        print("РЕЗУЛЬТАТИ СИМУЛЯЦІЇ")
        print("=" * 60)
        print(f"Народжено травоїдних: {self.total_births_herb}")
        print(f"Народжено хижаків: {self.total_births_pred}")
        print(f"Загинуло травоїдних: {self.total_deaths_herb}")
        print(f"Загинуло хижаків: {self.total_deaths_pred}")
        
        # Експорт логів
        self.export_logs()
        
        return self.history
    
    def export_logs(self):
        """Експортувати логи в CSV."""
        csv_name = "simulation_log.csv"
        with open(csv_name, 'w', newline='') as csvfile:
            if self.logs:
                fieldnames = self.logs[0].keys()
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.logs)
        print(f"Логи збережено в {csv_name}")

# =============================================================================
# ВІЗУАЛІЗАЦІЯ
# =============================================================================
class SimulationApp:
    """Головний додаток з панеллю параметрів та візуалізацією."""
    
    def __init__(self):
        self.history = []
        self.current_idx = 0
        self.simulation = None
        self.is_running = False
        self.timer = None
        
        # Назви дій
        self.ACTION_NAMES = ['← Ліво', '→ Право', '↑ Рух', 'X Їсти']
        self.ACTION_SYMBOLS = ['←', '→', '↑', 'X']
        
        # Параметри за замовчуванням
        self.params = {
            'grid_size': GRID_SIZE,
            'days': SIMULATION_DAYS,
            'plants': INITIAL_PLANTS,
            'herbivores': INITIAL_HERBIVORES,
            'predators': INITIAL_PREDATORS,
            'initial_energy': INITIAL_ENERGY,
            'max_energy_mult': MAX_ENERGY_MULTIPLIER,
            'plant_regrow_delay': PLANT_REGROW_DELAY,
            'energy_from_plant': ENERGY_FROM_PLANT
        }
        
        # Створюємо фігуру
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.canvas.manager.set_window_title('Симуляція харчового ланцюгу')
        
        # Панель параметрів зліва
        self.setup_params_panel()
        
        # Графік в центрі
        self.ax = self.fig.add_axes([0.22, 0.12, 0.5, 0.83])
        
        # Таблиця справа
        self.ax_table = self.fig.add_axes([0.74, 0.17, 0.24, 0.78])
        self.ax_table.axis('off')
        
        # Слайдер для прокрутки таблиці
        self.ax_slider = self.fig.add_axes([0.74, 0.12, 0.24, 0.03])
        self.table_slider = Slider(self.ax_slider, '', 0, 1, valinit=0, valstep=1)
        self.table_slider.on_changed(self.on_table_scroll)
        self.table_scroll_offset = 0
        self.table_data = []
        self.max_table_rows = 20  # Максимум рядків на екрані
        
        # Кнопки навігації внизу
        ax_prev = plt.axes([0.30, 0.02, 0.15, 0.05])
        ax_next = plt.axes([0.55, 0.02, 0.15, 0.05])
        
        self.btn_prev = Button(ax_prev, '← Попередній')
        self.btn_next = Button(ax_next, 'Наступний →')
        
        self.btn_prev.on_clicked(self.prev_day)
        self.btn_next.on_clicked(self.next_day)
        
        # Клавіатурна навігація
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # Показати початковий стан
        self.show_welcome()
    
    def setup_params_panel(self):
        """Створити панель параметрів зліва."""
        # Фон панелі (закінчується перед кнопками)
        self.ax_params = self.fig.add_axes([0.01, 0.28, 0.18, 0.67])
        self.ax_params.set_facecolor('#f0f0f0')
        self.ax_params.set_xticks([])
        self.ax_params.set_yticks([])
        self.ax_params.set_title('Параметри', fontsize=12, fontweight='bold', pad=10)
        
        # Текстові поля для параметрів
        self.text_boxes = {}
        
        # Базові координати панелі (повинні відповідати ax_params)
        panel_left = 0.01
        panel_bottom = 0.28
        panel_height = 0.67
        
        params_config = [
            ('grid_size', 'Розмір сітки:', 0.92),
            ('days', 'Кількість днів:', 0.84),
            ('plants', 'Рослин:', 0.76),
            ('herbivores', 'Травоїдних:', 0.68),
            ('predators', 'Хижаків:', 0.60),
            ('initial_energy', 'Поч. енергія:', 0.52),
            ('max_energy_mult', 'Множник макс.:', 0.44),
            ('plant_regrow_delay', 'Затр. рослин:', 0.36),
            ('energy_from_plant', 'Енергія росл. їжі:', 0.28),
        ]
        
        for param_name, label, y_rel in params_config:
            # Абсолютна Y позиція для текстового поля
            y_abs = panel_bottom + panel_height * y_rel
            
            # Мітка (зліва) - вирівняна по центру текстового поля
            self.ax_params.text(0.05, y_rel, label, fontsize=9,
                               transform=self.ax_params.transAxes, va='center')
            # Поле введення (справа від мітки)
            ax_box = self.fig.add_axes([panel_left + 0.10, y_abs - 0.018, 0.07, 0.035])
            text_box = TextBox(ax_box, '', initial=str(self.params[param_name]))
            text_box.on_submit(lambda text, p=param_name: self.update_param(p, text))
            self.text_boxes[param_name] = text_box
        
        # Кнопка "Згенерувати"
        self.ax_generate = self.fig.add_axes([0.02, 0.22, 0.16, 0.05])
        self.btn_generate = Button(self.ax_generate, '* ЗГЕНЕРУВАТИ', color='lightblue', hovercolor='deepskyblue')
        self.btn_generate.on_clicked(self.generate_simulation)
        self.is_generated = False
        
        # Кнопка "Запустити" (спочатку неактивна)
        self.ax_start = self.fig.add_axes([0.02, 0.16, 0.16, 0.05])
        self.btn_start = Button(self.ax_start, '▶ ЗАПУСТИТИ', color='lightgray', hovercolor='lightgray')
        self.btn_start.on_clicked(self.start_simulation)
        self.start_enabled = False
        
        # Кнопка "Графік популяції" (спочатку неактивна)
        self.ax_chart = self.fig.add_axes([0.02, 0.10, 0.16, 0.05])
        self.btn_chart = Button(self.ax_chart, '~ ГРАФІК', color='lightgray', hovercolor='lightgray')
        self.btn_chart.on_clicked(self.show_population_chart)
        self.chart_enabled = False
        
        # Статус
        self.ax_status = self.fig.add_axes([0.01, 0.04, 0.18, 0.05])
        self.ax_status.axis('off')
        self.status_text = self.ax_status.text(0.5, 0.5, 'Натисніть "Згенерувати"', 
                                                fontsize=9, ha='center', va='center',
                                                transform=self.ax_status.transAxes)
    
    def update_param(self, param_name, value):
        """Оновити параметр."""
        try:
            if param_name in ['grid_size', 'days', 'plants', 'herbivores', 'predators']:
                self.params[param_name] = int(value)
            else:
                self.params[param_name] = float(value)
        except ValueError:
            pass
    
    def show_welcome(self):
        """Показати початковий екран."""
        self.ax.clear()
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(0, 10)
        self.ax.text(5, 6, 'Симуляція харчового ланцюгу', 
                    fontsize=16, ha='center', fontweight='bold')
        self.ax.text(5, 4, 'Налаштуйте параметри зліва\nта натисніть "ЗГЕНЕРУВАТИ" та "ЗАПУСТИТИ"', 
                    fontsize=12, ha='center', color='gray')
        self.ax.text(5, 2, '← / → - навігація між днями після завершення', 
                    fontsize=10, ha='center', color='blue')
        self.ax.axis('off')
        
        self.ax_table.clear()
        self.ax_table.axis('off')
        self.fig.canvas.draw_idle()
    
    def generate_simulation(self, event=None):
        """Згенерувати карту з агентами (без запуску симуляції)."""
        if self.is_running:
            return
        
        # Прочитати поточні значення з полів введення
        try:
            self.params['grid_size'] = int(self.text_boxes['grid_size'].text)
            self.params['days'] = int(self.text_boxes['days'].text)
            self.params['plants'] = int(self.text_boxes['plants'].text)
            self.params['herbivores'] = int(self.text_boxes['herbivores'].text)
            self.params['predators'] = int(self.text_boxes['predators'].text)
            self.params['initial_energy'] = float(self.text_boxes['initial_energy'].text)
            self.params['max_energy_mult'] = float(self.text_boxes['max_energy_mult'].text)
            self.params['plant_regrow_delay'] = int(self.text_boxes['plant_regrow_delay'].text)
            self.params['energy_from_plant'] = float(self.text_boxes['energy_from_plant'].text)
        except ValueError as e:
            self.status_text.set_text('Помилка: невірні параметри!')
            return
        
        # Оновити глобальні параметри
        global GRID_SIZE, SIMULATION_DAYS, INITIAL_PLANTS, INITIAL_HERBIVORES, INITIAL_PREDATORS
        global INITIAL_ENERGY, MAX_ENERGY, MAX_ENERGY_MULTIPLIER, forest_size, forest_start, forest_end
        global PLANT_REGROW_DELAY, ENERGY_FROM_PLANT, ENERGY_FROM_HERBIVORE
        
        GRID_SIZE = self.params['grid_size']
        SIMULATION_DAYS = self.params['days']
        INITIAL_PLANTS = self.params['plants']
        INITIAL_HERBIVORES = self.params['herbivores']
        INITIAL_PREDATORS = self.params['predators']
        INITIAL_ENERGY = self.params['initial_energy']
        MAX_ENERGY_MULTIPLIER = self.params['max_energy_mult']
        MAX_ENERGY = INITIAL_ENERGY * MAX_ENERGY_MULTIPLIER  # Автоматичний розрахунок
        PLANT_REGROW_DELAY = self.params['plant_regrow_delay']
        ENERGY_FROM_PLANT = self.params['energy_from_plant']
        ENERGY_FROM_HERBIVORE = ENERGY_FROM_PLANT * 2  # Хижак отримує вдвічі більше
        
        # Перерахувати параметри лісу
        forest_size = int(GRID_SIZE * FOREST_RATIO)
        forest_start = (GRID_SIZE - forest_size) // 2 + 1
        forest_end = forest_start + forest_size - 1
        
        # Перевірка: кількість рослин не може перевищувати площу лісу
        max_plants = forest_size * forest_size
        if INITIAL_PLANTS > max_plants:
            self.status_text.set_text(f'Увага: макс. рослин = {max_plants}')
            INITIAL_PLANTS = max_plants
            self.params['plants'] = max_plants
        
        # Скинути лічильники ID агентів
        Agent._next_herbivore_id = 1
        Agent._next_predator_id = 1
        
        # Створити нову симуляцію
        self.simulation = Simulation()
        self.history = []
        
        # Зберегти початковий стан
        self.simulation.save_state(0)
        self.history = self.simulation.history.copy()
        self.current_idx = 0
        
        # Деактивувати кнопку графіка
        self.chart_enabled = False
        self.btn_chart.color = 'lightgray'
        self.btn_chart.hovercolor = 'lightgray'
        self.ax_chart.set_facecolor('lightgray')
        
        # Активувати кнопку "Запустити"
        self.is_generated = True
        self.start_enabled = True
        self.btn_start.color = 'lightgreen'
        self.btn_start.hovercolor = 'green'
        self.ax_start.set_facecolor('lightgreen')
        
        self.status_text.set_text('Згенеровано! Натисніть "Запустити"')
        self.update_plot()
        self.fig.canvas.draw_idle()
    
    def start_simulation(self, event=None):
        """Запустити симуляцію."""
        if self.is_running or not self.start_enabled:
            return
        
        self.is_running = True
        self.status_text.set_text('Симуляція запущена...')
        self.btn_start.label.set_text('⏳ ПРАЦЮЄ...')
        
        # Деактивувати кнопку генерації
        self.btn_generate.color = 'lightgray'
        self.btn_generate.hovercolor = 'lightgray'
        self.ax_generate.set_facecolor('lightgray')
        
        self.fig.canvas.draw_idle()
        
        # Запустити таймер для оновлення щосекунди
        self.current_day = 0
        self.timer = self.fig.canvas.new_timer(interval=500)  # 500 мс
        self.timer.add_callback(self.run_one_day)
        self.timer.start()
    
    def run_one_day(self):
        """Виконати один день симуляції."""
        if self.current_day >= self.params['days']:
            self.finish_simulation()
            return
        
        self.current_day += 1
        alive_herb, alive_pred = self.simulation.run_day(self.current_day)
        self.simulation.save_state(self.current_day)
        self.history = self.simulation.history.copy()
        self.current_idx = len(self.history) - 1
        
        self.status_text.set_text(f'День {self.current_day}/{self.params["days"]}')
        self.update_plot()
        
        # Перевірка на вимирання
        if alive_herb == 0 and alive_pred == 0:
            self.finish_simulation()
    
    def finish_simulation(self):
        """Завершити симуляцію."""
        if self.timer:
            self.timer.stop()
        self.is_running = False
        self.is_generated = False
        self.start_enabled = False
        self.status_text.set_text(f'Завершено! Днів: {len(self.history)-1}')
        self.btn_start.label.set_text('▶ ЗАПУСТИТИ')
        
        # Деактивувати кнопку запуску
        self.btn_start.color = 'lightgray'
        self.btn_start.hovercolor = 'lightgray'
        self.ax_start.set_facecolor('lightgray')
        
        # Реактивувати кнопку генерації
        self.btn_generate.color = 'lightblue'
        self.btn_generate.hovercolor = 'deepskyblue'
        self.ax_generate.set_facecolor('lightblue')
        
        # Активувати кнопку графіка
        self.chart_enabled = True
        self.btn_chart.color = 'lightyellow'
        self.btn_chart.hovercolor = 'yellow'
        self.ax_chart.set_facecolor('lightyellow')
        
        self.fig.canvas.draw_idle()
    
    def update_plot(self):
        self.ax.clear()
        self.ax_table.clear()
        self.ax_table.axis('off')
        
        if not self.history:
            self.show_welcome()
            return
        
        state = self.history[self.current_idx]
        day = state['day']
        plants = state['plants']
        herbivores = state['herbivores']
        predators = state['predators']
        alive_herb = state['alive_herb']
        alive_pred = state['alive_pred']
        eaten_plants = state.get('eaten_plants', [])
        eaten_herbivores = state.get('eaten_herbivores', [])
        
        # Візуалізація лісу
        forest_rect = Rectangle(
            (forest_start - 0.5, forest_start - 0.5),
            forest_end - forest_start + 1,
            forest_end - forest_start + 1,
            linewidth=2, edgecolor='darkgreen',
            facecolor='lightgreen', alpha=0.15,
            label='Ліс'
        )
        self.ax.add_patch(forest_rect)
        
        # Рослини (збільшений розмір для кращої видимості)
        if plants:
            px = [p[0] for p in plants]
            py = [p[1] for p in plants]
            self.ax.scatter(px, py, s=150, alpha=0.7, color='limegreen', 
                           marker='s', edgecolors='darkgreen', linewidths=1.5,
                           label=f'Рослини ({len(plants)})', zorder=1)
        
        # З'їдені рослини (червоний хрестик)
        if eaten_plants:
            epx = [p[0] for p in eaten_plants]
            epy = [p[1] for p in eaten_plants]
            self.ax.scatter(epx, epy, s=200, color='red', marker='x', 
                           linewidths=3, label=f'З\'їдено рослин ({len(eaten_plants)})', zorder=2)
        
        # З'їдені травоїдні (червоний хрестик більший)
        if eaten_herbivores:
            ehx = [p[0] for p in eaten_herbivores]
            ehy = [p[1] for p in eaten_herbivores]
            self.ax.scatter(ehx, ehy, s=250, color='darkred', marker='X', 
                           linewidths=3, label=f'З\'їдено травоїдних ({len(eaten_herbivores)})', zorder=2)
        
        # Назви дій
        ACTION_LABELS = ['←', '→', '↑', 'X']  # ліво, право, рух, їсти
        
        # Збираємо дані для таблиці
        table_data = []
        
        # Травоїдні (з напрямком, дією, енергією, ID та parent_id)
        # h = (x, y, direction, energy, alive, last_action, id, parent_id)
        live_herbs = [(h[0], h[1], h[2], h[3], 
                       h[5] if len(h) > 5 else -1, 
                       h[6] if len(h) > 6 else 0,
                       h[7] if len(h) > 7 else None) for h in herbivores if h[4]]
        if live_herbs:
            hx = [h[0] for h in live_herbs]
            hy = [h[1] for h in live_herbs]
            self.ax.scatter(hx, hy, s=80, alpha=0.9, color='blue',
                           marker='o', label=f'Травоїдні ({alive_herb})', zorder=3)
            
            # Напрямки, ID та дії
            for h in live_herbs:
                dx, dy = DIRECTIONS[h[2]]
                self.ax.arrow(h[0], h[1], dx*0.4, dy*0.4, 
                             head_width=0.3, head_length=0.2, 
                             fc='blue', ec='blue', alpha=0.6)
                # Надпис з ID та дією
                energy = h[3]
                action = h[4]
                agent_id = h[5]
                parent_id = h[6]
                action_label = ACTION_LABELS[action] if action >= 0 else ''
                label = f"T{agent_id}{action_label}"
                self.ax.text(h[0] + 0.3, h[1] + 0.3, label, fontsize=7, 
                            ha='left', va='bottom', color='darkblue',
                            fontweight='bold')
                # Дані для таблиці (агент, енергія, дія)
                if action == -2 and parent_id is not None:
                    action_name = f'(породжено від T{parent_id})'
                elif action >= 0:
                    action_name = self.ACTION_NAMES[action]
                else:
                    action_name = '—'
                table_data.append((f'T{agent_id}', f'{energy:.0f}', action_name, 'blue'))
        
        # Хижаки (з напрямком, дією, енергією, ID та parent_id)
        # p = (x, y, direction, energy, alive, last_action, id, parent_id)
        live_preds = [(p[0], p[1], p[2], p[3], 
                       p[5] if len(p) > 5 else -1, 
                       p[6] if len(p) > 6 else 0,
                       p[7] if len(p) > 7 else None) for p in predators if p[4]]
        if live_preds:
            px = [p[0] for p in live_preds]
            py = [p[1] for p in live_preds]
            self.ax.scatter(px, py, s=100, alpha=0.9, color='red',
                           marker='^', label=f'Хижаки ({alive_pred})', zorder=3)
            
            # Напрямки, ID та дії
            for p in live_preds:
                dx, dy = DIRECTIONS[p[2]]
                self.ax.arrow(p[0], p[1], dx*0.4, dy*0.4,
                             head_width=0.3, head_length=0.2,
                             fc='red', ec='red', alpha=0.6)
                # Надпис з ID та дією
                energy = p[3]
                action = p[4]
                agent_id = p[5]
                parent_id = p[6]
                action_label = ACTION_LABELS[action] if action >= 0 else ''
                label = f"P{agent_id}{action_label}"
                self.ax.text(p[0] + 0.3, p[1] + 0.3, label, fontsize=7,
                            ha='left', va='bottom', color='darkred',
                            fontweight='bold')
                # Дані для таблиці (агент, енергія, дія)
                if action == -2 and parent_id is not None:
                    action_name = f'(породжено від P{parent_id})'
                elif action >= 0:
                    action_name = self.ACTION_NAMES[action]
                else:
                    action_name = '—'
                table_data.append((f'P{agent_id}', f'{energy:.0f}', action_name, 'red'))
        
        # Зберігаємо дані таблиці для прокрутки
        self.table_data = table_data
        
        # Оновлюємо слайдер
        if len(table_data) > self.max_table_rows:
            max_scroll = len(table_data) - self.max_table_rows
            self.table_slider.valmax = max_scroll
            self.table_slider.ax.set_xlim(0, max_scroll)
            self.ax_slider.set_visible(True)
        else:
            self.table_slider.valmax = 0
            self.ax_slider.set_visible(False)
            self.table_scroll_offset = 0
        
        # Малюємо таблицю
        self.draw_table()
        
        self.ax.legend(loc='upper right', fontsize=10)
        self.ax.set_title(
            f"День {day} / {len(self.history)-1}  |  "
            f"Травоїдних: {alive_herb}  |  Хижаків: {alive_pred}",
            fontsize=12, fontweight='bold'
        )
        self.ax.set_xlim(0, GRID_SIZE + 1)
        self.ax.set_ylim(0, GRID_SIZE + 1)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        
        self.fig.canvas.draw_idle()
    
    def draw_table(self):
        """Малює таблицю з урахуванням прокрутки."""
        self.ax_table.clear()
        self.ax_table.axis('off')
        self.ax_table.set_title('Стан агентів', fontsize=12, fontweight='bold', pad=10)
        
        table_data = self.table_data
        
        if table_data:
            # Заголовок таблиці (3 колонки)
            self.ax_table.text(0.08, 0.97, 'Агент', fontsize=9, fontweight='bold', 
                              transform=self.ax_table.transAxes, va='top')
            self.ax_table.text(0.35, 0.97, 'Енергія', fontsize=9, fontweight='bold',
                              transform=self.ax_table.transAxes, va='top')
            self.ax_table.text(0.65, 0.97, 'Дія', fontsize=9, fontweight='bold',
                              transform=self.ax_table.transAxes, va='top')
            
            # Лінія під заголовком
            self.ax_table.plot([0.05, 0.95], [0.94, 0.94], color='black', linewidth=1,
                              transform=self.ax_table.transAxes)
            
            # Дані таблиці з урахуванням прокрутки
            y_pos = 0.91
            row_height = 0.04
            start_idx = int(self.table_scroll_offset)
            end_idx = min(start_idx + self.max_table_rows, len(table_data))
            
            for i, (agent_id, energy, action_name, color) in enumerate(table_data[start_idx:end_idx]):
                self.ax_table.text(0.08, y_pos, agent_id, fontsize=9, color=color,
                                  fontweight='bold', transform=self.ax_table.transAxes, va='top')
                self.ax_table.text(0.38, y_pos, energy, fontsize=9, color='black',
                                  transform=self.ax_table.transAxes, va='top', ha='center')
                self.ax_table.text(0.65, y_pos, action_name, fontsize=9, color='black',
                                  transform=self.ax_table.transAxes, va='top')
                y_pos -= row_height
            
            # Показуємо інформацію про прокрутку
            if len(table_data) > self.max_table_rows:
                info = f"Показано {start_idx+1}-{end_idx} з {len(table_data)}"
                self.ax_table.text(0.5, 0.02, info, fontsize=8, color='gray',
                                  ha='center', transform=self.ax_table.transAxes)
        else:
            self.ax_table.text(0.5, 0.5, 'Немає живих агентів', fontsize=10, 
                              ha='center', va='center', color='gray',
                              transform=self.ax_table.transAxes)
        
        self.fig.canvas.draw_idle()
    
    def on_table_scroll(self, val):
        """Обробник прокрутки таблиці."""
        self.table_scroll_offset = int(val)
        self.draw_table()
    
    def prev_day(self, event=None):
        if self.is_running or not self.history:
            return
        if self.current_idx > 0:
            self.current_idx -= 1
            self.update_plot()
    
    def next_day(self, event=None):
        if self.is_running or not self.history:
            return
        if self.current_idx < len(self.history) - 1:
            self.current_idx += 1
            self.update_plot()
    
    def show_population_chart(self, event=None):
        """Показати графік популяції по днях."""
        if not self.chart_enabled or not self.history:
            return
        
        # Збираємо дані з історії
        days = []
        herbivores_count = []
        predators_count = []
        plants_count = []
        
        for state in self.history:
            days.append(state['day'])
            herbivores_count.append(state['alive_herb'])
            predators_count.append(state['alive_pred'])
            plants_count.append(len(state['plants']))
        
        # Створюємо нове вікно
        fig_chart, ax_chart = plt.subplots(figsize=(10, 6))
        
        # Малюємо лінії
        ax_chart.plot(days, herbivores_count, 'b-', linewidth=2, label='Травоїдні', marker='o', markersize=3)
        ax_chart.plot(days, predators_count, 'r-', linewidth=2, label='Хижаки', marker='^', markersize=3)
        ax_chart.plot(days, plants_count, 'g-', linewidth=2, label='Рослини', marker='s', markersize=3)
        
        # Налаштування осей
        ax_chart.set_xlabel('День', fontsize=12)
        ax_chart.set_ylabel('Кількість', fontsize=12)
        ax_chart.set_title('Динаміка популяції', fontsize=14, fontweight='bold')
        ax_chart.legend(loc='best', fontsize=10)
        ax_chart.grid(True, alpha=0.3)
        
        # Заповнення під лініями (для кращої візуалізації)
        ax_chart.fill_between(days, herbivores_count, alpha=0.2, color='blue')
        ax_chart.fill_between(days, predators_count, alpha=0.2, color='red')
        ax_chart.fill_between(days, plants_count, alpha=0.1, color='green')
        
        # Мінімум Y = 0
        ax_chart.set_ylim(bottom=0)
        ax_chart.set_xlim(left=0)
        
        plt.tight_layout()
        plt.show()
    
    def on_key(self, event):
        """Обробка клавіш."""
        if self.is_running:
            return
        if event.key == 'left':
            self.prev_day()
        elif event.key == 'right':
            self.next_day()
    
    def show(self):
        plt.show()

# =============================================================================
# ГОЛОВНА ПРОГРАМА
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("СИМУЛЯЦІЯ ХАРЧОВОГО ЛАНЦЮГУ З НЕЙРОННИМИ МЕРЕЖАМИ")
    print("=" * 60)
    print("Налаштуйте параметри в інтерфейсі та натисніть 'ЗАПУСТИТИ'")
    print("Після завершення: ← / → для навігації між днями")
    print("=" * 60)
    
    app = SimulationApp()
    app.show()
