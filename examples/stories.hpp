// Very short stories to train on, made by a program. Each one can only be finished by looking back:
// "sara found a red ball . she put the ..." must go on with "ball".
#pragma once
#include <random>
#include <string>
#include <vector>

namespace stories {

struct Person { const char* name; const char* pronoun; };
struct Place { const char* preposition; const char* name; };

const std::vector<Person> PEOPLE = {{"sara", "she"}, {"emma", "she"}, {"nora", "she"}, {"lina", "she"},
                                    {"adam", "he"},  {"omar", "he"},  {"leo", "he"},   {"tom", "he"}};
const std::vector<const char*> VERBS = {"found", "bought", "had"};
const std::vector<const char*> COLORS = {"red", "blue", "green", "yellow", "black", "white"};
const std::vector<const char*> THINGS = {"ball", "book", "hat", "cup", "key", "coin", "shoe", "pen"};
const std::vector<Place> PLACES = {{"in", "box"},   {"in", "bag"},   {"in", "drawer"}, {"in", "basket"},
                                   {"on", "table"}, {"on", "chair"}, {"on", "shelf"},  {"on", "bed"}};
const char* const END = "<end>";

inline std::vector<std::string> words() {
    std::vector<std::string> list = {END, ".", "a", "the", "she", "he", "put", "in", "on", "wanted", "looked"};
    for (const auto& p : PEOPLE) list.push_back(p.name);
    for (const auto& v : VERBS) list.push_back(v);
    for (const auto& c : COLORS) list.push_back(c);
    for (const auto& t : THINGS) list.push_back(t);
    for (const auto& p : PLACES) list.push_back(p.name);
    return list;
}

struct Story {
    // The words, with the end token last.
    std::vector<std::string> words;
    // Positions whose word is decided by an earlier part of the story.
    std::vector<size_t> decided;
};

// One color and thing pair in eight is never used for training, only for the final test.
inline bool held_out(size_t color, size_t thing) { return (color + thing) % 8 == 0; }

inline Story make(std::mt19937& rng, bool test) {
    auto pick = [&](size_t count) { return static_cast<size_t>(rng() % count); };
    size_t color, thing;
    do {
        color = pick(COLORS.size());
        thing = pick(THINGS.size());
    } while (held_out(color, thing) != test);
    size_t first = pick(PEOPLE.size());
    size_t second = (first + 1 + pick(PEOPLE.size() - 1)) % PEOPLE.size();  // somebody else
    const Person &a = PEOPLE[first], &b = PEOPLE[second];
    const Place& place = PLACES[pick(PLACES.size())];

    Story story;
    auto say = [&](const char* word) { story.words.push_back(word); };
    auto recall = [&](const char* word) {
        story.decided.push_back(story.words.size());
        story.words.push_back(word);
    };

    say(a.name); say(VERBS[pick(VERBS.size())]); say("a"); say(COLORS[color]); say(THINGS[thing]); say(".");
    recall(a.pronoun); say("put"); say("the"); recall(THINGS[thing]);
    say(place.preposition); say("the"); say(place.name); say(".");
    if (pick(2) == 0) {
        say(b.name); say("wanted"); say("the"); recall(THINGS[thing]); say(".");
        recall(b.pronoun); say("looked"); recall(place.preposition); say("the"); recall(place.name); say(".");
        recall(b.pronoun); say("found"); say("the"); recall(COLORS[color]); recall(THINGS[thing]); say(".");
    }
    say(END);
    return story;
}

}  // namespace stories
