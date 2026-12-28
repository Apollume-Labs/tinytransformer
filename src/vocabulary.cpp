#include "tinytransformer/vocabulary.hpp"
#include <stdexcept>
#include <utility>

namespace tt {

static bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

Vocabulary::Vocabulary(std::vector<std::string> words) : list(std::move(words)) {
    if (list.empty()) throw std::invalid_argument("Vocabulary: no words");
    for (size_t i = 0; i < list.size(); i++) {
        if (list[i].empty()) throw std::invalid_argument("Vocabulary: empty word");
        for (char c : list[i])
            if (is_space(c)) throw std::invalid_argument("Vocabulary: a word has a space in it");
        if (!ids.emplace(list[i], static_cast<int>(i)).second)
            throw std::invalid_argument("Vocabulary: \"" + list[i] + "\" is there twice");
    }
}

int Vocabulary::id(const std::string& word) const {
    auto found = ids.find(word);
    if (found == ids.end()) throw std::invalid_argument("Unknown word: \"" + word + "\"");
    return found->second;
}

std::vector<int> Vocabulary::encode(const std::string& text) const {
    std::vector<int> tokens;
    std::string word;
    auto finish_word = [&] {
        if (!word.empty()) tokens.push_back(id(word));
        word.clear();
    };
    for (char c : text) {
        if (is_space(c)) {
            finish_word();
        } else if (c == '.') {
            finish_word();
            tokens.push_back(id("."));
        } else {
            word += (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        }
    }
    finish_word();
    return tokens;
}

std::string Vocabulary::decode(const std::vector<int>& tokens) const {
    std::string text;
    for (int token : tokens) {
        if (token < 0 || token >= static_cast<int>(list.size()))
            throw std::out_of_range("Vocabulary: token id outside the vocabulary");
        if (!text.empty()) text += ' ';
        text += list[token];
    }
    return text;
}

}  // namespace tt
