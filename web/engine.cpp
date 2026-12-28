// The bridge between the page and the library. It has no model code of its own: it calls the same
// functions as any C++ program. Built with Emscripten, see `make web`.
#include "../examples/stories.hpp"
#include "tinytransformer/model_file.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <sstream>

using emscripten::val;

namespace {

// Longer texts than the training stories (up to 32 words) work, but the model gets worse and slower.
constexpr size_t MAX_TOKENS = 48;

val to_js(const std::vector<double>& numbers) {
    val array = val::array();
    for (double number : numbers) array.call<void>("push", number);
    return array;
}

val to_js(const std::vector<std::string>& words) {
    val array = val::array();
    for (const auto& word : words) array.call<void>("push", word);
    return array;
}

class Engine {
public:
    explicit Engine(const std::string& file) : saved(read(file)), trained(saved.model) {}

    // Trained weights, or the random ones that the training in examples/train.cpp starts with.
    void use_trained(bool yes) {
        saved.model = yes ? trained : tt::Transformer(trained.config, /*seed=*/1);
    }

    val info() const {
        val result = val::object();
        result.set("layers", trained.config.num_layers);
        result.set("heads", trained.config.num_heads);
        result.set("weights", static_cast<double>(trained.parameter_count()));
        result.set("words", to_js(saved.vocabulary.words()));
        result.set("end", std::string(stories::END));
        result.set("maxTokens", static_cast<double>(MAX_TOKENS));
        return result;
    }

    // Everything the page shows about one text, or {error} with a sentence for the reader.
    val analyze(const std::string& text, double temperature, int top_k) const {
        return guarded([&] {
            std::vector<int> tokens = tokens_of(text);
            val result = val::object();

            std::vector<std::string> words;
            for (int token : tokens) words.push_back(saved.vocabulary.words()[token]);
            result.set("words", to_js(words));

            val layers = val::array();
            for (const auto& layer : saved.model.attention_maps(tokens)) {
                val heads = val::array();
                for (const auto& head : layer) {
                    val rows = val::array();
                    for (const auto& row : head) rows.call<void>("push", to_js(row));
                    heads.call<void>("push", rows);
                }
                layers.call<void>("push", heads);
            }
            result.set("attention", layers);

            tt::Sampler sampler(temperature, top_k);
            result.set("next", to_js(sampler.probabilities(saved.model.forward(tokens).back())));
            return result;
        });
    }

    // The text with up to `count` more words. It stops when the model ends the story.
    val generate(const std::string& text, int count, double temperature, int top_k, unsigned seed) const {
        return guarded([&] {
            std::vector<int> tokens = tokens_of(text);
            int room = static_cast<int>(MAX_TOKENS - tokens.size());
            tt::Sampler sampler(temperature, top_k, seed);
            tokens = saved.model.generate(tokens, std::min(count, room), sampler, saved.vocabulary.id(stories::END));
            val result = val::object();
            result.set("text", saved.vocabulary.decode(tokens));
            return result;
        });
    }

private:
    tt::SavedModel saved;
    tt::Transformer trained;

    static tt::SavedModel read(const std::string& file) {
        std::istringstream in(file);
        return tt::load_model(in);
    }

    std::vector<int> tokens_of(const std::string& text) const {
        std::vector<int> tokens = saved.vocabulary.encode(text);
        if (tokens.empty()) throw std::invalid_argument("Write at least one word.");
        if (tokens.size() > MAX_TOKENS)
            throw std::invalid_argument("The text is too long. The limit is " + std::to_string(MAX_TOKENS) + " words.");
        return tokens;
    }

    template <typename F>
    static val guarded(F f) {
        try {
            return f();
        } catch (const std::exception& error) {
            val result = val::object();
            result.set("error", std::string(error.what()));
            return result;
        }
    }
};

}  // namespace

EMSCRIPTEN_BINDINGS(tinytransformer) {
    emscripten::class_<Engine>("Engine")
        .constructor<std::string>()
        .function("useTrained", &Engine::use_trained)
        .function("info", &Engine::info)
        .function("analyze", &Engine::analyze)
        .function("generate", &Engine::generate);
}
