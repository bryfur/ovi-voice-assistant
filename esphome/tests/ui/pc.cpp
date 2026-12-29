#include "pc.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sys/wait.h>
#include <unistd.h>

std::vector<uint16_t> Pc::panel(WIDTH *HEIGHT);
std::vector<std::string> Pc::sent;
std::vector<std::pair<std::string, int>> Pc::changed;
size_t Pc::pixels, Pc::memory;
std::vector<Test> Test::all;

static uint32_t clock_us;
static std::vector<uint16_t> next_page(WIDTH *HEIGHT), kept(WIDTH *HEIGHT);

namespace ovi_screens {
uint32_t now_ms() { return clock_us / 1000; }
uint32_t now_us() { return clock_us; }
void *bulk_alloc(size_t n) {
  auto *p = static_cast<size_t *>(malloc(n + 16));
  *p = n, Pc::memory += n;
  return p + 2;
}
void bulk_free(void *p) {
  if (p == nullptr) return;
  Pc::memory -= static_cast<size_t *>(p)[-2];
  free(static_cast<size_t *>(p) - 2);
}
uint16_t *tile_memory() { static uint16_t *tile = new uint16_t[TILE]; return tile; }  // on the heap, for the sanitizer to guard
void put_tile(const uint16_t *tile, const Patch &a, Page page) {
  if (a.area() > TILE || a.left < 0 || a.top < 0 || a.right > WIDTH || a.bottom > HEIGHT) return failed(__FILE__, __LINE__, "a tile off the panel");
  auto &to = page == Page::PANEL ? Pc::panel : next_page;
  for (int y = a.top; y < a.bottom; y++) memcpy(&to[y * WIDTH + a.left], tile + (y - a.top) * a.width(), a.width() * 2);
  Pc::pixels += a.area();
}
void put_tile_doubled(const uint16_t *tile, const Patch &a, int left, int top) {
  if (a.area() > TILE || left + 2 * a.right > WIDTH || top + 2 * a.bottom > HEIGHT) return failed(__FILE__, __LINE__, "a doubled tile off the panel");
  for (int y = 0; y < 2 * a.height(); y++) for (int x = 0; x < 2 * a.width(); x++) Pc::panel[(top + 2 * a.top + y) * WIDTH + left + 2 * a.left + x] = tile[y / 2 * a.width() + x / 2];
  Pc::pixels += a.area();
}
void keep_panel() { kept = Pc::panel; }
void fade_panel(float part) { for (int i = 0; i < WIDTH * HEIGHT; i++) Pc::panel[i] = part >= 0.5f ? next_page[i] : kept[i]; }
void send(const std::string &json) { Pc::sent.push_back(json); }
void change_setting(const std::string &key, int value) { Pc::changed.push_back({key, value}); }
}  // namespace ovi_screens

Device::Device() : stage(model) {
  Pc::sent.clear(), Pc::changed.clear();
  this->model.connected = this->model.time_known = true;
  this->model.hour = 12, this->model.minute = 0, this->model.weekday = 2, this->model.day = 29, this->model.month = 12;
  this->open("home");
}
void Device::wait(float seconds) {
  for (int i = 0; i < std::lround(seconds * 60); i++) clock_us += 16667, this->stage.frame(1 / 60.0f);
}
void Device::drag(int x, int y, int to_x, int to_y) {
  this->touch(Touch::DOWN, x, y);
  for (int i = 1; i <= 10; i++) this->wait(0.02f), this->touch(Touch::MOVE, x + (to_x - x) * i / 10, y + (to_y - y) * i / 10);
  this->touch(Touch::UP, to_x, to_y);
}
Item *Device::find(const std::string &label) {
  for (bool exact : {true, false}) for (auto &item : this->stage.screen()->items) {
    if (item->alpha.to < 0.3f) continue;
    if (auto *t = dynamic_cast<Text *>(item.get()); t != nullptr && (exact ? t->text == label : t->text.find(label) != std::string::npos)) return t;
    if (auto *b = dynamic_cast<Button *>(item.get()); b != nullptr && (exact ? b->label == label : b->label.find(label) != std::string::npos)) return b;
  }
  return nullptr;
}
static void middle(Device &d, Item *item, int &x, int &y) {
  Screen &s = *d.stage.screen();
  Patch b = item->box().moved(item->x, item->y - (item->scrolls ? s.scroll.now : 0));
  x = (b.left + b.right) / 2, y = (b.top + b.bottom) / 2;
}
bool Device::tap(const std::string &label) {
  Item *item = this->find(label);
  if (item == nullptr) return false;
  int x, y;
  middle(*this, item, x, y);
  this->tap(x, y);
  return true;
}
bool Device::tap_icon(uint32_t code) {
  for (auto &item : this->stage.screen()->items) {
    auto *icon = dynamic_cast<Icon *>(item.get());
    if (icon == nullptr || icon->code != code || icon->alpha.to < 0.3f) continue;
    this->tap(icon->x, icon->y);
    return true;
  }
  return false;
}

std::string sent(const std::string &part) {
  for (auto it = Pc::sent.rbegin(); it != Pc::sent.rend(); ++it) if (it->find(part) != std::string::npos) return *it;
  return "";
}
int lit(int top, int bottom) {
  int n = 0;
  for (int i = top * WIDTH; i < bottom * WIDTH; i++) if (uint16_t p = Pc::panel[i]; true) n += (p >> 11) > 10 || (p >> 5 & 63) > 20 || (p & 31) > 14;
  return n;
}
void save(const std::string &file) {
  std::ofstream f(file, std::ios::binary);
  f << "P6 " << WIDTH << " " << HEIGHT << " 255\n";
  for (uint16_t p : Pc::panel) for (int v : {(p >> 11) * 255 / 31, (p >> 5 & 63) * 255 / 63, (p & 31) * 255 / 31}) f.put(char(v));
}

static int failures;
void failed(const char *file, int line, const std::string &what) { printf("    %s:%d: %s\n", strrchr(file, '/') ? strrchr(file, '/') + 1 : file, line, what.c_str()), failures++; }

// Every test in a process of its own, as many at once as there are cores.
int main(int argc, char **argv) {
  std::ifstream f(argc > 1 ? argv[1] : "assets.bin", std::ios::binary);
  static std::vector<char> data((std::istreambuf_iterator<char>(f)), {});
  if (data.empty() || !load_fonts(reinterpret_cast<const uint8_t *>(data.data()))) return puts("no fonts"), 2;
  setup_light();
  std::string only = argc > 2 ? argv[2] : "";
  struct Job { Test test; pid_t pid; int out; };
  std::vector<Job> jobs;
  auto start = std::chrono::steady_clock::now();
  for (auto &test : Test::all) {
    if (std::string(test.name).find(only) == std::string::npos) continue;
    int pipe_[2];
    if (pipe(pipe_) != 0) return 2;
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
      dup2(pipe_[1], 1), dup2(pipe_[1], 2), close(pipe_[0]);
      alarm(60);
      test.run();
      fflush(stdout);
      _exit(failures != 0);
    }
    close(pipe_[1]);
    jobs.push_back({test, pid, pipe_[0]});
  }
  int bad = 0;
  for (auto &job : jobs) {
    std::string out;
    char part[4096];
    for (ssize_t n; (n = read(job.out, part, sizeof(part))) > 0;) out.append(part, n);
    int status;
    waitpid(job.pid, &status, 0);
    if (status == 0) continue;
    bad++;
    printf("--- FAIL: %s%s\n%.3000s", job.test.name, WIFSIGNALED(status) ? WTERMSIG(status) == SIGALRM ? " (hangs)" : " (crashed)" : "", out.c_str());
  }
  printf("%s: %zu UI tests in %.1f s, %d failed\n", bad ? "FAIL" : "ok", jobs.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), bad);
  return bad != 0;
}
