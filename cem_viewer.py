"""Live monitor for one CEM evaluation process (pygame/SDL)."""
from collections import deque
import os

import pygame


class CEMViewer:
    WIDTH, HEIGHT = 940, 568
    BG = (19, 28, 34)
    PANEL = (28, 41, 47)
    TEXT = (234, 241, 238)
    MUTED = (165, 185, 184)
    ACCENT = (104, 219, 181)
    TARGET = (238, 188, 104)

    def __init__(self, planner="icem"):
        self.planner = "iCEM" if planner == "icem" else "CEM"

    def __enter__(self):
        # On X11 SDL may implement a plain window surface using GLX. Keep the
        # UI framebuffer in software so MuJoCo can bind EGL on this thread.
        os.environ["SDL_FRAMEBUFFER_ACCELERATION"] = "0"
        pygame.display.init()
        pygame.font.init()
        try:
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption(f"{self.planner} Control · LeWM")
            font = pygame.font.match_font("notosanscjksc,droidsansfallbackfull")
            self.font = pygame.font.Font(font, 18)
            self.large = pygame.font.Font(font, 26)
            self.chinese = bool(font)
            self.paused = False
            self.button = pygame.Rect(788, 20, 128, 42)
            self.clock = pygame.time.Clock()
            self.angles = deque(maxlen=120)
            self.screen.fill(self.BG)
            self.text("正在加载模型和参考轨迹", "Loading checkpoint and reference", 24, 28)
            pygame.display.flip()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        pygame.display.quit()
        pygame.font.quit()

    def text(self, zh, en, x, y, color=None, large=False):
        font = self.large if large else self.font
        self.screen.blit(font.render(zh if self.chinese else en, True, color or self.TEXT), (x, y))

    def button_label(self, finished):
        pygame.draw.rect(self.screen, self.PANEL, self.button, border_radius=8)
        if finished:
            self.text("关闭", "Close", 814, 28)
        elif self.paused:
            self.text("继续", "Resume", 814, 28, self.ACCENT)
        else:
            self.text("暂停", "Pause", 814, 28)

    def update(self, observation, target_image, *, scene, episode, episodes, seed, step,
               steps, epoch, angle, threshold, success, terminal):
        if step == 0:
            self.angles.clear()
        self.angles.append(angle)
        self.screen.fill(self.BG)
        self.text(f"{self.planner}  /  {scene}", f"{self.planner}  /  {scene}", 24, 11, large=True)
        self.text(f"回合 {episode}/{episodes}    种子 {seed}    权重 epoch {epoch}",
                  f"Episode {episode}/{episodes}    Seed {seed}    Epoch {epoch}", 24, 50, self.MUTED)
        for x, image, zh, en in (
            (24, observation["pixels"], "固定相机", "Fixed camera"),
            (324, observation["pixels_wrist"], "腕部相机", "Wrist camera"),
            (624, target_image, "参考目标 · 规划末步", "Reference at planning horizon"),
        ):
            self.text(zh, en, x, 86)
            h, w = image.shape[:2]
            surface = pygame.image.frombuffer(image.tobytes(), (w, h), "RGB")
            self.screen.blit(pygame.transform.scale(surface, (256, 256)), (x, 120))
        self.text(f"门角 {angle:.1f}°", f"Door {angle:.1f}°", 24, 392, self.ACCENT, large=True)
        self.text(f"目标 {threshold:.0f}°", f"Target {threshold:.0f}°", 230, 400, self.TARGET)
        self.text(f"控制步 {step}/{steps}", f"Step {step}/{steps}", 413, 400)
        state = ("成功", "Success") if success else ("回合结束", "Horizon reached") if terminal else ("运行中", "Running")
        self.text(*state, 750, 400, self.ACCENT if success else self.TEXT)
        plot = pygame.Rect(24, 444, 892, 80)
        pygame.draw.rect(self.screen, self.PANEL, plot, border_radius=6)
        def y(degrees):
            return plot.bottom - 3 - int(min(1, max(0, degrees/90)) * (plot.height-6))
        pygame.draw.line(self.screen, self.TARGET, (plot.left, y(threshold)), (plot.right-1, y(threshold)))
        points = [(plot.x + i*(plot.width-1)//119, y(a)) for i,a in enumerate(self.angles)]
        if len(points) > 1:
            pygame.draw.lines(self.screen, self.ACCENT, False, points, 2)
        self.text("近 120 步门角   ·   空格暂停 / 继续，Esc 退出",
                  "Last 120 angles   ·   Space to pause / resume, Esc to exit", 24, 531, self.MUTED)
        self.button_label(False)
        pygame.display.flip()

    def proceed(self, finished=False):
        """Wait only when paused or displaying the last frame."""
        if finished:
            self.button_label(True)
            pygame.display.flip()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return False
                click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.button.collidepoint(event.pos)
                if click or (event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE):
                    if finished:
                        return False
                    self.paused = not self.paused
                    self.button_label(False)
                    pygame.display.flip()
            if not finished and not self.paused:
                return True
            self.clock.tick(30)
