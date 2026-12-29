#include "pc.h"

#include <random>

TEST(every_part_can_be_drawn) {
  for (const char *part : {
           R"({"type":"text","text":"Hello","size":"huge"})", R"({"type":"number","value":"42","unit":"km","label":"Far"})", R"({"type":"number","value":"many"})",
           R"({"type":"row","items":[{"type":"text","text":"a"},{"type":"card","grow":2,"items":[{"type":"text","text":"b"}]}]})", R"({"type":"list","items":[{"icon":"sun","text":"One","detail":"More","right":"3"},{"mark":"2","text":"Two"}]})",
           R"({"type":"timeline","items":[{"when":"9 AM","text":"Up","detail":"Early"},{"when":"Noon","text":"Eat"}]})", R"({"type":"table","rows":[["","A","B"],["Price","1","2"]]})",
           R"({"type":"chart","values":[1,3,2],"labels":["a","b","c"]})", R"({"type":"chart","kind":"bar","values":[1,3,2]})", R"({"type":"balls","items":[{"text":"Earth","value":12742,"label":"12,742 km"},{"text":"Mars","value":6779}]})",
           R"({"type":"bars","items":[{"text":"A","value":3},{"text":"B","value":1}]})", R"({"type":"progress","value":0.4,"label":"Half"})", R"({"type":"ring","value":0.4,"text":"4/10"})", R"({"type":"button","text":"Go","icon":"play"})",
           R"({"type":"icon","name":"rabbit","size":"giant"})", R"({"type":"icon","name":"heart","size":"huge"})", R"({"type":"icon","name":"no such thing"})",
       }) {
    Device d;
    d.canvas("[" + std::string(part) + "]");
    SAME(d.name(), "canvas");
    if (lit() < 300) failed(__FILE__, __LINE__, std::string("nothing to be seen of ") + part);
  }
}

TEST(a_tap_tells_the_server_and_waits) {
  Device d;
  d.canvas(R"([{"type":"button","text":"Read","tap":"read"},{"type":"button","text":"Other","tap":"other"}])");
  CHECK(d.tap("Read"));
  CHECK(sent("\"tap\"").find("\"id\":\"read\"") != std::string::npos);
  CHECK(d.stage.waiting());
  size_t n = Pc::sent.size();
  d.wait(1), d.tap("Read"), d.tap("Other"), d.wait(1);
  SAME(double(Pc::sent.size()), double(n));  // it is being worked on
  d.canvas(R"([{"type":"button","text":"Next","tap":"next"}])");
  CHECK(!d.stage.waiting());
  CHECK(d.tap("Next"));
  SAME(double(Pc::sent.size()), double(n + 1));
}

TEST(an_answer_in_words_ends_the_wait) {
  Device d;
  d.canvas(R"([{"type":"button","text":"Read","tap":"read"}])");
  d.tap("Read");
  d.model.voice = Model::Voice::SPEAKING, d.wait(0.2f);
  CHECK(!d.stage.waiting());
}

TEST(long_screens_scroll_and_can_be_touched_there) {
  Device d;
  std::string rows;
  for (int i = 0; i < 30; i++) rows += std::string(i ? "," : "") + "{\"text\":\"Row " + std::to_string(i) + "\",\"tap\":\"row" + std::to_string(i) + "\"}";
  d.canvas("[{\"type\":\"list\",\"items\":[" + rows + "]}]");
  d.drag(500, 560, 500, 150), d.wait(1.5f);
  float at = d.stage.screen()->scroll.now;
  CHECK(at > 200);
  d.tap(500, 300);
  std::string id = sent("\"tap\"");
  CHECK(id.find("row") != std::string::npos);
  CHECK(id.find("\"row0\"") == std::string::npos);
}

TEST(closing_says_so) {
  Device d;
  d.canvas(R"([{"type":"text","text":"Hi"}])");
  CHECK(d.tap_icon(icon::BACK));
  d.wait(1);
  CHECK(!sent("closed").empty());
  SAME(d.name(), "home");
}

TEST(long_words_are_wrapped_not_lost) {
  Device d;
  std::string text;
  for (int i = 0; i < 40; i++) text += "word ";
  d.canvas("[{\"type\":\"list\",\"items\":[{\"mark\":\"1\",\"text\":\"" + text + "\"}]},{\"type\":\"text\",\"text\":\"under it\"}]");
  auto *row = dynamic_cast<Text *>(d.find("word word")), *under = dynamic_cast<Text *>(d.find("under it"));
  CHECK(row != nullptr && row->lines.size() >= 2);
  CHECK(under != nullptr && row != nullptr && under->y.to >= row->y.to + row->height());
}

TEST(the_same_screen_again_does_not_leak) {
  Device d;
  for (int i = 0; i < 5; i++) d.canvas(R"([{"type":"chart","values":[1,3,2]},{"type":"button","text":"Go"}])");
  size_t before = Pc::memory;
  for (int i = 0; i < 40; i++) d.canvas(R"([{"type":"chart","values":[1,3,2]},{"type":"button","text":"Go"}])", ",\"calm\":true");
  CHECK(Pc::memory < before + 5000);
}

// What a model may come up with: valid screens with things missing, of another kind, too long, or cut off
static void break_things(unsigned seed) {
  static const char *const SCREENS[] = {
      R"({"title":"A","accent":"amber","body":[{"type":"row","gap":44,"items":[{"type":"column","items":[{"type":"text","text":"Soup","size":"huge"}]},{"type":"number","value":"20","unit":"min","label":"Total"}]},{"type":"list","bare":true,"items":[{"mark":"1","text":"Cut","detail":"small"}]}]})",
      R"({"title":"B","accent":"#12AB34","body":[{"type":"timeline","items":[{"when":"9 AM","text":"Up","detail":"x"}]},{"type":"table","rows":[["a","b"],["c","d"]]},{"type":"chart","kind":"bar","values":[1,2,3],"labels":["a","b","c"]}]})",
      R"({"title":"C","body":[{"type":"balls","items":[{"text":"E","value":12742,"label":"km"},{"text":"M","value":3}]},{"type":"bars","items":[{"text":"E","value":5}]},{"type":"ring","value":0.4,"text":"4"},{"type":"card","color":"mint","tap":"x","items":[{"type":"icon","name":"cat","size":"giant"}]}]})"};
  static const char *const JUNK[] = {"null", "-1", "1e30", "\"\"", "[]", "{}", "true", "[[[[]]]]", "\"\\u0000\"", "\"𝄞 é ü …\"", "99999999999", "{\"type\":\"row\",\"items\":[]}", "0.0000001", "-1e30"};
  std::mt19937 random(seed);
  Device d;
  for (int i = 0; i < 60; i++) {
    std::string s = SCREENS[random() % 3];
    for (int n = random() % 4 + 1; n > 0; n--) {
      size_t at = random() % s.size();
      switch (random() % 4) {
        case 0: if ((at = s.find(':', at)) != std::string::npos) {  // another value
            size_t end = s.find_first_of(",}", at);
            if (s[at + 1] != '[' && s[at + 1] != '{' && end != std::string::npos) s.replace(at + 1, end - at - 1, JUNK[random() % std::size(JUNK)]);
          } break;
        case 1: if ((at = s.find(":\"", at)) != std::string::npos) s.insert(at + 2, std::string(random() % 3000, "ab c"[random() % 4])); break;
        case 2: s.erase(at, random() % 12); break;
        case 3: if ((at = s.find('{', at)) != std::string::npos && at > 0) s.insert(at, std::string(JUNK[random() % std::size(JUNK)]) + ","); break;
      }
    }
    d.hear("{\"t\":\"canvas\",\"ui\":" + s + "}"), d.wait(0.12f);
    d.tap(random() % WIDTH, random() % HEIGHT);
    if (random() % 4 == 0) d.drag(500, 500, 500, 100);
  }
  d.canvas(R"([{"type":"text","text":"Still here"}])");
  CHECK(d.shows("Still here"));
}
TEST(broken_screens_1) { break_things(1); }
TEST(broken_screens_2) { break_things(2); }
TEST(broken_screens_3) { break_things(3); }
TEST(broken_screens_4) { break_things(4); }
TEST(broken_screens_5) { break_things(5); }
TEST(broken_screens_6) { break_things(6); }

TEST(broken_messages) {
  Device d;
  for (const char *s : {"", "{", "[]", "null", "{}", "{\"t\":5}", "{\"t\":\"timers\"}", "{\"t\":\"timers\",\"list\":[1,null,{}]}", "{\"t\":\"weather\"}", "{\"t\":\"weather\",\"hours\":[[],[1]],\"days\":[[]]}", "{\"t\":\"stocks\",\"list\":[{}]}",
                        "{\"t\":\"alarms\",\"list\":[{\"hour\":99,\"minute\":-5}]}", "{\"t\":\"show\",\"screen\":\"nowhere\"}", "{\"t\":\"music\",\"on\":true,\"length\":0,\"art\":99}", "{\"t\":\"canvas\"}", "{\"t\":\"canvas\",\"ui\":5}", "{\"t\":\"forget\",\"image\":3}"}) {
    d.hear(s), d.wait(0.1f);
    for (const char *name : {"home", "timers", "alarms", "weather", "stocks", "music"}) d.stage.go(name), d.wait(0.15f);
  }
}
