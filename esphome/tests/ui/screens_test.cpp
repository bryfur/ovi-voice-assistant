#include "pc.h"

#include <set>

static const char *const WEATHER = R"({"t":"weather","place":"Town","temp":41,"feels":36,"high":44,"low":31,"wind":9,"humidity":62,"code":2,"day":true,"hours":[[12,41,2,1,0],[13,42,2,1,5],[14,44,1,1,0],[15,43,2,1,5],[16,40,3,1,10],[17,37,61,0,40],[18,35,63,0,75],[19,34,63,0,80]],"days":[["Tue",31,44,2,80],["Wed",28,39,3,10],["Thu",25,36,71,60]]})";
static const char *const MUSIC = R"({"t":"music","on":true,"title":"A Song","artist":"Somebody","position":74,"length":281,"art":-1,"one":"#C8489A","two":"#5A6BFF"})";
static std::string stocks() {
  std::string list;
  for (const char *s : {"AAA", "BBB", "CCC", "DDD"}) {
    list += std::string(list.empty() ? "" : ",") + "{\"s\":\"" + s + "\",\"n\":\"Name\",\"p\":101,\"c\":100,\"v\":[0,20,40,60,80,100]}";
  }
  return "{\"t\":\"stocks\",\"session\":\"open\",\"length\":0.5,\"list\":[" + list + "]}";
}

TEST(every_screen_shows_something) {
  Device d;
  d.hear(WEATHER), d.hear(MUSIC), d.hear(stocks());
  for (const char *name : {"home", "voice", "music", "timers", "alarms", "weather", "stocks", "settings"}) {
    if (std::string(name) == "voice") d.model.voice = Model::Voice::LISTENING;
    d.open(name);
    SAME(d.name(), name);
    if (lit() < 1500) failed(__FILE__, __LINE__, std::string(name) + " is nearly black");
    d.model.voice = Model::Voice::OFF;
  }
}

TEST(a_still_screen_costs_nothing) {
  Device d;
  d.hear(WEATHER);
  for (const char *name : {"home", "timers", "alarms", "weather", "settings"}) {
    d.open(name), d.wait(3);
    Pc::pixels = 0, d.wait(1);
    if (Pc::pixels > 60 * 20000) failed(__FILE__, __LINE__, std::string(name) + " paints " + std::to_string(Pc::pixels / 60) + " pixels a frame for nothing");
  }
}

TEST(memory_does_not_grow) {
  Device d;
  d.hear(WEATHER), d.hear(MUSIC), d.hear(stocks());
  size_t before = 0;
  for (int round = 0; round < 6; round++) {
    for (const char *name : {"home", "voice", "music", "timers", "alarms", "weather", "stocks", "settings"}) d.stage.go(name), d.wait(0.6f);
    d.canvas(R"([{"type":"text","text":"Hello"},{"type":"button","text":"Go"}])");
    d.open("home");
    if (round == 1) before = Pc::memory;
  }
  CHECK(Pc::memory < before + 20000);
}

TEST(swiping_goes_through_the_screens) {
  Device d;
  std::set<std::string> been;
  for (int i = 0; i < 6; i++) d.drag(800, 300, 200, 310), d.wait(1), been.insert(d.name());
  CHECK(been.count("stocks") && been.count("music"));
  for (int i = 0; i < 8; i++) d.drag(200, 300, 800, 310), d.wait(1), been.insert(d.name());
  CHECK(been.count("weather") && been.count("timers") && been.count("alarms"));
}

TEST(a_timer_is_set_shown_and_stopped) {
  Device d;
  d.open("timers");
  CHECK(d.tap("5"));
  CHECK(sent("\"timer\"").find("\"seconds\":300") != std::string::npos);
  d.hear(R"({"t":"timers","list":[{"label":"pasta","left":300,"total":300}]})"), d.wait(2);
  CHECK(d.shows("4:58") || d.shows("4:59"));  // it counts down by itself
  CHECK(d.shows("pasta"));
  CHECK(d.tap("Cancel"));
  CHECK(sent("\"do\":\"cancel\"").find("pasta") != std::string::npos);
  d.open("home");
  CHECK(d.tap("pasta"));
  d.wait(1);
  SAME(d.name(), "timers");
}

TEST(a_timer_that_rings_comes_to_the_front) {
  Device d;
  d.open("stocks");
  d.hear(R"({"t":"timers","list":[{"label":"","left":0,"total":60,"ringing":true}]})"), d.wait(1);
  SAME(d.name(), "timers");
  CHECK(d.tap("Stop"));
  CHECK(!sent("\"do\":\"cancel\"").empty());
}

TEST(an_alarm_is_set_by_touch) {
  Device d;
  d.open("alarms");
  CHECK(d.tap_icon(icon::PLUS));
  d.wait(0.5f);
  CHECK(d.tap_icon(icon::CARET_UP));  // 7 to 8
  CHECK(d.tap("M"));
  CHECK(d.tap("Set alarm"));
  std::string s = sent("\"alarm\"");
  CHECK(s.find("\"hour\":8") != std::string::npos);
  CHECK(s.find("\"days\":2") != std::string::npos);
}

TEST(alarms_are_listed_and_removed) {
  Device d;
  std::string list;
  for (int i = 1; i <= 7; i++) list += std::string(i > 1 ? "," : "") + "{\"id\":" + std::to_string(i) + ",\"label\":\"number " + std::to_string(i) + "\",\"hour\":7,\"minute\":0,\"when\":\"Today\"}";
  d.hear("{\"t\":\"alarms\",\"list\":[" + list + "]}");
  d.open("alarms");
  CHECK(d.shows("Number 1"));
  CHECK(d.tap_icon(icon::CLOSE));
  CHECK(sent("\"cancel\"").find("\"number\":1") != std::string::npos);
  d.drag(500, 500, 500, 120), d.wait(1);
  CHECK(d.stage.screen()->scroll.now > 50);
}

TEST(an_alarm_rings_snoozes_and_goes_home) {
  Device d;
  d.open("music");
  d.hear(R"({"t":"alarms","list":[{"id":4,"label":"gym","hour":7,"minute":0,"when":"Today","ringing":true}]})"), d.wait(1);
  SAME(d.name(), "alarms");
  CHECK(d.shows("Gym"));
  CHECK(d.tap("Snooze"));
  CHECK(!sent("snooze").empty());
  CHECK(d.tap("Stop"));
  CHECK(sent("\"cancel\"").find("\"number\":4") != std::string::npos);
  d.hear(R"({"t":"alarms","list":[]})"), d.wait(1);
  SAME(d.name(), "home");
}

TEST(words_show_while_one_talks) {
  Device d;
  d.model.voice = Model::Voice::LISTENING;
  d.open("voice");
  CHECK(d.shows("listening"));
  int hint = lit(170, 260);
  d.hear(R"({"t":"voice","heard":"","guess":"can you hear"})"), d.wait(1);
  CHECK(!d.shows("listening"));
  CHECK(hint > 500 && lit(170, 260) > 500);
  std::string text;
  for (int i = 0; i < 60; i++) text += "word" + std::to_string(i) + " ", d.hear("{\"t\":\"voice\",\"heard\":\"" + text + "\",\"guess\":\"more to come\"}"), d.wait(0.1f);
  d.hear(R"({"t":"voice","heard":"Short."})"), d.wait(1);
  d.hear(R"({"t":"voice","more":"A reply that is long enough to be broken into lines, "})"), d.wait(0.3f);
  d.hear(R"({"t":"voice","more":"and goes on."})"), d.wait(1);
  CHECK(d.shows("goes on"));
  CHECK(d.tap_icon(icon::CLOSE));
  CHECK(!sent("\"stop\"").empty());
}

TEST(music_buttons_reach_the_server) {
  Device d;
  d.hear(MUSIC), d.open("music");
  CHECK(d.shows("A Song"));
  CHECK(d.tap_icon(icon::PAUSE));
  CHECK(!sent("\"pause\"").empty());
  CHECK(d.tap_icon(icon::NEXT));
  CHECK(!sent("\"next\"").empty());
}

TEST(settings_change) {
  Device d;
  d.open("settings");
  d.drag(300, 180, 700, 180), d.wait(0.2f);
  CHECK(!Pc::changed.empty() && Pc::changed.back().first == "brightness" && Pc::changed.back().second > 50);
  CHECK(d.tap("5 min"));
  CHECK(Pc::changed.back() == std::make_pair(std::string("sleep"), 5));
  d.tap(300, 380), d.wait(0.5f);
  CHECK(d.shows("Looking for networks") || d.shows("WiFi"));
  d.model.networks = {{"One", -50, true}, {"Two", -60, false}}, d.stage.model_changed(), d.wait(0.5f);
  CHECK(d.tap("One"));  // it asks for the password
  d.wait(0.5f);
  CHECK(d.shows("Password"));
  for (int x : {100, 300, 500, 700, 100, 300, 500, 700}) d.tap(x, 310);
  CHECK(!d.shows("Password"));
  auto *typed = dynamic_cast<Text *>(d.stage.screen()->items[3].get());
  CHECK(typed != nullptr && typed->text.size() == 8);
}

TEST(stocks_turn_under_the_finger) {
  Device d;
  d.hear(stocks()), d.open("stocks"), d.wait(3);
  CHECK(!sent("watch").empty());
  for (int i = 0; i < 20; i++) d.tap(890, 150 + 20 * i);
  d.drag(300, 300, 600, 300), d.wait(1);
  d.hear(R"({"t":"stocks","session":"closed","length":1,"list":[]})"), d.wait(1);
}

TEST(it_works_without_a_server_or_the_time) {
  Device d;
  d.model.connected = d.model.time_known = false, d.stage.model_changed();
  for (const char *name : {"home", "music", "timers", "alarms", "weather", "stocks", "settings"}) d.open(name);
}

static int set_to(const std::string &key) {
  for (auto it = Pc::changed.rbegin(); it != Pc::changed.rend(); ++it) if (it->first == key) return it->second;
  return -1;
}

TEST(the_server_turns_the_knobs) {
  Device d;
  d.hear(R"({"t":"set","key":"volume","value":250})"), d.hear(R"({"t":"set","key":"brightness","value":0})"), d.hear(R"({"t":"set","key":"nothing","value":7})");
  SAME(set_to("volume"), 100);
  SAME(set_to("brightness"), 5);
  SAME(set_to("nothing"), -1);
  d.hear(R"({"t":"set","key":"screen","value":0})");
  SAME(set_to("screen"), 0);
  d.hear(R"({"t":"alarms","list":[{"id":1,"hour":7,"minute":0,"ringing":true}]})");
  SAME(set_to("screen"), 1);  // an alarm lights a dark screen
}
