import numpy as np
import random
import pygame

class PixelRunnerEnv:
    """
    2D side-scrolling RL environment.
    Observation = [player_y, player_v, next_obstacle_x, next_obstacle_y, speed]
    Action: 0 = do nothing, 1 = jump
    """

    def __init__(self, max_steps=300):
        self.screen_w = 400
        self.screen_h = 200
        self.player_x = 50
        self.gravity = 0.8
        self.jump_v = -10
        self.speed = 4
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.player_y = self.screen_h - 30
        self.player_v = 0
        self.obstacles = []
        self.spawn_timer = 0
        self.steps = 0
        return self._get_obs()

    def _get_obs(self):
        next_obs = None
        for ob in self.obstacles:
            if ob["x"] + ob["w"] > self.player_x:
                if next_obs is None or ob["x"] < next_obs["x"]:
                    next_obs = ob

        if next_obs is None:
            next_x = float(self.screen_w)
            next_y = float(self.screen_h - 30)
        else:
            next_x = float(next_obs["x"] - self.player_x)
            next_y = float(self.screen_h - next_obs["h"])

        return np.array([self.player_y, self.player_v, next_x, next_y, self.speed], dtype=np.float32)

    def _spawn_obstacle(self):
        h = random.randint(15, 40)
        w = random.randint(15, 25)
        x = self.screen_w + 10
        y = self.screen_h - h
        self.obstacles.append({"x": x, "y": y, "w": w, "h": h})

    def step(self, action):
        self.steps += 1
        reward = 1
        done = False

        if action == 1 and self.player_y >= self.screen_h - 30 - 1:
            self.player_v = self.jump_v

        self.player_v += self.gravity
        self.player_y += self.player_v
        if self.player_y > self.screen_h - 30:
            self.player_y = self.screen_h - 30
            self.player_v = 0

        for ob in self.obstacles:
            ob["x"] -= self.speed

        self.spawn_timer += 1
        if self.spawn_timer > 30 and random.random() < 0.2:
            self._spawn_obstacle()
            self.spawn_timer = 0

        self.obstacles = [ob for ob in self.obstacles if ob["x"] + ob["w"] > 0]

        for ob in self.obstacles:
            px, py, pw, ph = self.player_x, self.player_y, 10, 20
            if px < ob["x"] + ob["w"] and px + pw > ob["x"] and py < ob["y"] + ob["h"] and py + ph > ob["y"]:
                reward = -100
                done = True
                break

        if self.steps >= self.max_steps:
            done = True

        return self._get_obs(), reward, done, {}

    def render(self):
    # Lazy-init pygame window
        if not hasattr(self, "screen"):
            pygame.init()
            self.screen = pygame.display.set_mode((self.screen_w, self.screen_h))
            pygame.display.set_caption("PixelRunner RL Game")
            self.clock = pygame.time.Clock()

    # Background
        self.screen.fill((135, 206, 235))  # sky blue

        # Ground
        pygame.draw.rect(self.screen, (50, 205, 50), (0, self.screen_h - 10, self.screen_w, 10))

        # Player (red box)
        pygame.draw.rect(self.screen, (255, 50, 50),
                        (self.player_x, self.player_y - 20, 10, 20))

        # Obstacles (gray)
        for ob in self.obstacles:
            pygame.draw.rect(self.screen, (80, 80, 80),
                            (ob["x"], ob["y"], ob["w"], ob["h"]))

        pygame.display.update()
        self.clock.tick(60)  # 60 FPS


    def close(self):
        if hasattr(self, "screen"):
            pygame.quit()