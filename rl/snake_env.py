from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple

import numpy as np

Point = Tuple[int, int]

@dataclass
class GameSnapshot:
    width: int
    height: int
    snake: List[Point]
    food: Point
    direction: str
    score: int
    steps: int
    done: bool
    
class SnakeEnv:
    ACTION_LEFT = 0
    ACTION_STRAIGHT = 1
    ACTION_RIGHT = 2

    DIRECTIONS = ["UP", "RIGHT", "DOWN", "LEFT"]

    def __init__(self, width: int = 20, height: int = 20) -> None:
        self.width = width
        self.height = height
        self.reset()

    def reset(self) -> np.ndarray:
        cx, cy = self.width // 2, self.height // 2
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.direction_idx = 1  # RIGHT
        self.score = 0
        self.steps = 0
        self.done = False
        self._place_food()
        self.steps_since_food = 0
        return self.get_state()

    def _place_food(self) -> None:
        while True:
            food = (random.randint(0, self.width - 1), random.randint(0, self.height - 1))
            if food not in self.snake:
                self.food = food
                return

    def _turn(self, action: int) -> None:
        if action == self.ACTION_LEFT:
            self.direction_idx = (self.direction_idx - 1) % 4
        elif action == self.ACTION_RIGHT:
            self.direction_idx = (self.direction_idx + 1) % 4

    def _next_head(self) -> Point:
        x, y = self.snake[0]
        direction = self.DIRECTIONS[self.direction_idx]
        if direction == "UP":
            return (x, y - 1)
        if direction == "DOWN":
            return (x, y + 1)
        if direction == "LEFT":
            return (x - 1, y)
        return (x + 1, y)

    def _is_collision(self, p: Point) -> bool:
        x, y = p
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        if p in self.snake[:-1]:
            return True
        return False

    def step(self, action: int):
        if self.done:
            return self.get_state(), 0.0, True, {}

        self.steps += 1
        self.steps_since_food += 1
        self._turn(action)
        new_head = self._next_head()

        reward = -0.01  # small step cost

        old_distance = self._distance_to_food(self.snake[0])
        new_distance = self._distance_to_food(new_head)
        if new_distance < old_distance:
            reward += 0.05
        else:
            reward -= 0.02

        if self._is_collision(new_head):
            self.done = True
            reward = -10.0
            return self.get_state(), reward, True, {}

        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score += 1
            reward = 10.0
            self.steps_since_food = 0
            self._place_food()
        else:
            self.snake.pop()

        starvation_limit = max(100, len(self.snake) * 12)
        if self.steps_since_food > starvation_limit:
            self.done = True
            reward = -5.0

        return self.get_state(), reward, self.done, {}

    def _distance_to_food(self, p: Point) -> float:
        return abs(p[0] - self.food[0]) + abs(p[1] - self.food[1])

    def _danger(self, direction_idx: int) -> int:
        current = self.direction_idx
        if direction_idx == -1:
            direction = (current - 1) % 4
        elif direction_idx == 1:
            direction = (current + 1) % 4
        else:
            direction = current

        x, y = self.snake[0]
        if self.DIRECTIONS[direction] == "UP":
            p = (x, y - 1)
        elif self.DIRECTIONS[direction] == "DOWN":
            p = (x, y + 1)
        elif self.DIRECTIONS[direction] == "LEFT":
            p = (x - 1, y)
        else:
            p = (x + 1, y)
        return int(self._is_collision(p))

    def get_state(self) -> np.ndarray:
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        direction = self.DIRECTIONS[self.direction_idx]

        state = np.array([
            self._danger(0),
            self._danger(-1),
            self._danger(1),
            int(direction == "UP"),
            int(direction == "RIGHT"),
            int(direction == "DOWN"),
            int(direction == "LEFT"),
            int(food_x < head_x),
            int(food_x > head_x),
            int(food_y < head_y),
            int(food_y > head_y),
            abs(food_x - head_x) / self.width,
            abs(food_y - head_y) / self.height,
            len(self.snake) / (self.width * self.height),
        ], dtype=np.float32)
        return state

    def snapshot(self) -> GameSnapshot:
        return GameSnapshot(
            width=self.width,
            height=self.height,
            snake=self.snake,
            food=self.food,
            direction=self.DIRECTIONS[self.direction_idx],
            score=self.score,
            steps=self.steps,
            done=self.done,
        )