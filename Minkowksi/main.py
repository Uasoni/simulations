import pygame
import math
import sys

# Initialize Pygame
pygame.init()

# Screen setup
WIDTH, HEIGHT = 1700, 600
MAIN_WIDTH = 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Lorentz Transformation Visualizer")
clock = pygame.time.Clock()

# Constants
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED   = (255, 0, 0)
BLUE  = (0, 0, 255)
YELLOW = (255, 255, 0)
ORIGIN = (MAIN_WIDTH // 2, HEIGHT // 2)

# Parameters
velocity = 0.0  # v in units of c
c = 1.0
scale = 50  # pixels per unit
threshold = 0.2

def lorentz_transform(x, t, v):
    gamma = 1 / math.sqrt(1 - v**2)
    x_prime = gamma * (x - v * t)
    t_prime = gamma * (t - v * x)
    return x_prime, t_prime

# Store events in S' frame (will be transformed back to S)
events_s_prime = []
history = []

# Time tracker
global_time = -5
speed_sim = 0.01
playing = False

def draw_axes(v):
    for i in range(0, HEIGHT, scale):
        pygame.draw.line(screen, WHITE, (0, i), (MAIN_WIDTH, i))
    for i in range(0, MAIN_WIDTH, scale):
        pygame.draw.line(screen, WHITE, (i, 0), (i, HEIGHT))

    # Lorentz transformed axes (hyperbolic rotation)
    gamma = 1 / math.sqrt(1 - v**2)

    # x'-axis: t' = 0 => t = v * x
    x1 = -MAIN_WIDTH // 2 // scale
    x2 = MAIN_WIDTH // 2 // scale
    t1 = v * x1
    t2 = v * x2
    pygame.draw.line(screen, RED,
        (ORIGIN[0] + x1 * scale, ORIGIN[1] - t1 * scale),
        (ORIGIN[0] + x2 * scale, ORIGIN[1] - t2 * scale), 5)

    # t'-axis: x' = 0 => x = v * t
    t1 = -HEIGHT // 2 // scale
    t2 = HEIGHT // 2 // scale
    x1 = v * t1
    x2 = v * t2
    pygame.draw.line(screen, RED,
        (ORIGIN[0] + x1 * scale, ORIGIN[1] - t1 * scale),
        (ORIGIN[0] + x2 * scale, ORIGIN[1] - t2 * scale), 5)

def draw_events(v):
    for (x_prime, t_prime) in events_s_prime:
        x, t = lorentz_transform(x_prime, t_prime, -v)  # transform to S
        screen_x = ORIGIN[0] + int(x * scale)
        screen_y = ORIGIN[1] - int(t * scale)
        pygame.draw.circle(screen, YELLOW, (screen_x, screen_y), 5)

def draw_number_line(v, t):
    line_y = HEIGHT - 50
    line_origin = MAIN_WIDTH + MAIN_WIDTH // 2
    pygame.draw.line(screen, WHITE, (MAIN_WIDTH+50, line_y), (min(WIDTH - 50, MAIN_WIDTH*2+50), line_y), 5)
    for i in range(MAIN_WIDTH+50, min(WIDTH - 50, MAIN_WIDTH*2+50)+1, scale):
        pygame.draw.line(screen, WHITE, (i, line_y - 10), (i, line_y + 10), 2)

    for (x_prime, t_prime) in events_s_prime:
        x, tp = lorentz_transform(x_prime, t_prime, -v)
        if abs(tp - t) < threshold:
            dot_x = line_origin + int(x * scale)
            pygame.draw.circle(screen, YELLOW, (dot_x, line_y), 7)

    time_txt = pygame.font.SysFont("Arial", 20).render(f"t = {t:.2f}", True, WHITE)
    screen.blit(time_txt, (MAIN_WIDTH + 10, line_y - 30))
    speed_txt = pygame.font.SysFont("Arial", 20).render(f"v = {speed_sim:.2f}", True, WHITE)
    screen.blit(speed_txt, (MAIN_WIDTH + 10, line_y - 50))

def draw_time_line(t):
    screen_y = ORIGIN[1] - int(t * scale)
    pygame.draw.line(screen, BLUE, (0, screen_y), (MAIN_WIDTH, screen_y), 2)

# Main loop
running = True
while running:
    screen.fill(BLACK)

    # Handle events
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            if mx < MAIN_WIDTH:
                x = (mx - ORIGIN[0]) / scale
                t = -(my - ORIGIN[1]) / scale
                if abs(x) < MAIN_WIDTH / (2 * scale) and abs(t) < HEIGHT / (2 * scale):
                    x_prime, t_prime = lorentz_transform(x, t, velocity)
                    events_s_prime.append((x_prime, t_prime))
                    history.append((x, t))
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                playing = not playing
                if not playing:
                    global_time = -5
            if event.key == pygame.K_z:
                if events_s_prime:
                    item = history.pop()
                    events_s_prime.remove(item)

    # Key controls
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        velocity = max(velocity - 0.01, -0.99)
    if keys[pygame.K_RIGHT]:
        velocity = min(velocity + 0.01, 0.99)

    if keys[pygame.K_DOWN]:
        speed_sim = max(speed_sim - 0.01, 0.01)
    if keys[pygame.K_UP]:
        speed_sim = min(speed_sim + 0.01, 0.1)

    # Draw
    pygame.draw.line(screen, WHITE, (0, ORIGIN[1]), (MAIN_WIDTH, ORIGIN[1]), 5)
    pygame.draw.line(screen, WHITE, (ORIGIN[0], 0), (ORIGIN[0], HEIGHT), 5)
    draw_axes(velocity)
    draw_events(velocity)
    draw_number_line(velocity, global_time)
    draw_time_line(global_time)

    if playing:
        if global_time < 5:
            global_time += speed_sim
        else:
            global_time = -5
            playing = False

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()
