#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace tt {

// Turns text into token ids and back. One token is one word, and "." is a word too.
class Vocabulary {
public:
    // Words must be different, not empty, and without spaces.
    explicit Vocabulary(std::vector<std::string> words);

    // Capital letters A-Z become small. Throws std::invalid_argument, with the word, if it is unknown.
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& tokens) const;

    bool contains(const std::string& word) const { return ids.count(word) > 0; }
    int id(const std::string& word) const;
    const std::vector<std::string>& words() const { return list; }

private:
    std::vector<std::string> list;
    std::unordered_map<std::string, int> ids;
};

}  // namespace tt
