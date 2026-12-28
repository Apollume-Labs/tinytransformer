// A small test program without a test framework. Exit code 0 means every check passed.
#include "../examples/stories.hpp"
#include "tinytransformer/model_file.hpp"
#include "tinytransformer/training.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace tt;

static int failures = 0;

static void check(bool ok, const std::string& name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) failures++;
}

static bool close(const Matrix& A, const Matrix& B, double tolerance = 1e-9) {
    if (A.size() != B.size()) return false;
    for (size_t i = 0; i < A.size(); i++) {
        if (A[i].size() != B[i].size()) return false;
        for (size_t j = 0; j < A[i].size(); j++)
            if (!(std::abs(A[i][j] - B[i][j]) <= tolerance)) return false;
    }
    return true;
}

template <typename Error, typename F>
static bool throws(F f) {
    try { f(); } catch (const Error&) { return true; }
    return false;
}

// Same formula as matrix() in reference.py.
static Matrix fixed_matrix(int rows, int cols, int seed) {
    Matrix M(rows, std::vector<double>(cols));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) M[i][j] = ((i * 7 + j * 3 + seed * 5) % 11 - 5) / 5.0;
    return M;
}

static void test_matrix() {
    Matrix A = {{1, 2, 3}, {4, 5, 6}};
    check(close(transpose(A), {{1, 4}, {2, 5}, {3, 6}}), "transpose");
    check(close(matmul(A, transpose(A)), {{14, 32}, {32, 77}}), "matmul");
    check(close(add(A, scale(A, -1)), {{0, 0, 0}, {0, 0, 0}}), "add and scale");
    check(throws<std::invalid_argument>([&] { matmul(A, A); }), "matmul rejects wrong shapes");
    check(throws<std::invalid_argument>([&] { add(A, transpose(A)); }), "add rejects wrong shapes");
    check(throws<std::invalid_argument>([&] { transpose({}); }), "transpose rejects an empty matrix");
}

static void test_layers() {
    Matrix P = softmax({{1000, 1000}, {0, std::log(3.0)}});
    check(close(P, {{0.5, 0.5}, {0.25, 0.75}}), "softmax, also with large numbers");
    check(close(relu({{-1, 0, 2}}), {{0, 0, 2}}), "relu");
    check(close(layer_norm({{1, 3}}), {{-1, 1}}, 1e-5), "layer norm");
    check(close(feedforward({{1, -1}}, {{1, 0}, {0, 1}}, {{2, 3}, {4, 5}}), {{2, 3}}), "feed-forward");
}

static void test_positional_encoding() {
    Matrix PE = positional_encoding(6, 8);
    check(close({PE[0]}, {{0, 1, 0, 1, 0, 1, 0, 1}}), "positional encoding, first position");
    check(close(positional_encoding(2, 8, 4), {PE[4], PE[5]}), "positional encoding with an offset");
    check(positional_encoding(2, 5)[1][4] != 0.0, "positional encoding with an odd size");
}

static void test_attention() {
    Matrix X = fixed_matrix(4, 6, 1);
    MultiHeadAttention mha(3, 6);
    check(close(mha.concat_heads(mha.split_heads(X)), X), "split and concat heads");
    check(throws<std::invalid_argument>([] { MultiHeadAttention(3, 8); }), "d_model must divide by heads");
    check(throws<std::invalid_argument>([&] { attention(X, {X[0]}, {X[0]}, true); }), "causal needs enough keys");

    Matrix changed = X;
    changed[3] = {9, -9, 9, -9, 9, -9};
    Matrix before = mha.forward(X, X, X, true), after = mha.forward(changed, changed, changed, true);
    before.pop_back();
    after.pop_back();
    check(close(before, after), "a causal token does not see later tokens");
}

static void test_block_matches_numpy() {
    TransformerBlock block(2, 4, 6);
    block.mha.W_q = fixed_matrix(4, 4, 1);
    block.mha.W_k = fixed_matrix(4, 4, 2);
    block.mha.W_v = fixed_matrix(4, 4, 3);
    block.mha.W_o = fixed_matrix(4, 4, 4);
    block.W1 = fixed_matrix(4, 6, 5);
    block.W2 = fixed_matrix(6, 4, 6);

    // Printed by tests/reference.py
    Matrix expected = {
        {-1.407636080837, -0.136222846533, 0.136222846533, 1.407636080837},
        {-0.198521900873, 0.711993546134, -1.545499165482, 1.032027520221},
        {-0.215797371859, -0.464926104063, 1.664291210207, -0.983567734285},
    };
    check(close(block.forward(fixed_matrix(3, 4, 0)), expected), "block gives the same numbers as NumPy");
}

static void test_model() {
    Transformer model({20, 12, 3, 2, 24}, 7);
    std::vector<int> tokens = {3, 1, 4, 1, 5, 9};
    Matrix full = model.forward(tokens);
    check(full.size() == 6 && full[0].size() == 20, "one row of logits per token");

    std::vector<KVCache> caches(2);
    Matrix cached = model.forward_cached({3, 1, 4}, caches);  // three tokens together, then one by one
    for (int token : {1, 5, 9}) cached.push_back(model.forward_cached({token}, caches)[0]);
    check(close(cached, full), "KV cache gives the same logits as the full pass");
    check(caches[1].size() == 6, "cache counts its tokens");
    caches[1].clear();
    check(caches[1].size() == 0, "cache clears");

    auto text = model.generate(tokens, 10);
    check(text.size() == 16 && std::equal(tokens.begin(), tokens.end(), text.begin()), "generate keeps the prompt");
    check(text == model.generate(tokens, 10, false), "generate is the same with and without the cache");
    check(close(Transformer({20, 12, 3, 2, 24}, 7).forward(tokens), full), "the same seed gives the same model");
    check(throws<std::out_of_range>([&] { model.forward({20}); }), "unknown token ids are rejected");
    check(throws<std::invalid_argument>([&] { model.forward({}); }), "an empty prompt is rejected");
}

static void test_attention_maps() {
    Transformer model({20, 12, 3, 2, 24}, 7);
    auto maps = model.attention_maps({3, 1, 4, 1});
    check(maps.size() == 2 && maps[0].size() == 3 && maps[0][0].size() == 4, "one attention map per layer and head");

    bool rows_add_up = true, no_later_tokens = true;
    for (const auto& layer : maps)
        for (const auto& head : layer)
            for (size_t i = 0; i < head.size(); i++) {
                double sum = 0.0;
                for (size_t j = 0; j < head[i].size(); j++) {
                    sum += head[i][j];
                    if (j > i && head[i][j] != 0.0) no_later_tokens = false;
                }
                if (std::abs(sum - 1.0) > 1e-9) rows_add_up = false;
            }
    check(rows_add_up, "attention weights of a token add up to 1");
    check(no_later_tokens, "attention maps give nothing to later tokens");
}

static void test_sampling() {
    const std::vector<double> logits = {0.0, std::log(3.0), std::log(6.0)};
    check(close({Sampler(1.0).probabilities(logits)}, {{0.1, 0.3, 0.6}}), "sampler, temperature 1");
    check(close({Sampler(0.5).probabilities(logits)}, {{1 / 46.0, 9 / 46.0, 36 / 46.0}}), "sampler, low temperature");
    check(close({Sampler(0.0).probabilities(logits)}, {{0, 0, 1}}), "sampler, temperature 0 takes the best");
    check(close({Sampler(1e-300).probabilities(logits)}, {{0, 0, 1}}), "sampler, tiny temperature stays finite");
    check(close({Sampler(1.0, 2).probabilities(logits)}, {{0, 1 / 3.0, 2 / 3.0}}), "sampler, top k");
    check(throws<std::invalid_argument>([] { Sampler(-1.0); }), "sampler rejects a negative temperature");

    Sampler sampler(1.0, 0, 5);
    std::vector<double> counts(3, 0.0);
    for (int i = 0; i < 20000; i++) counts[sampler.pick(logits)] += 1.0 / 20000;
    check(close({counts}, {{0.1, 0.3, 0.6}}, 0.02), "sampler picks as often as the probabilities say");

    Transformer model({20, 12, 3, 2, 24}, 7);
    Sampler greedy(0.0);
    auto text = model.generate({3, 1, 4}, 10);
    check(model.generate({3, 1, 4}, 10, greedy) == text, "generate with temperature 0 is the greedy text");
    check(model.generate({3, 1, 4}, 10, greedy, text[3]).size() == 4, "generate stops after the end token");
}

// The gradient says how the loss changes when one weight moves a little. So move it, and look.
static void test_gradients() {
    Transformer model({7, 6, 2, 2, 5}, 3);
    const std::vector<int> tokens = {1, 4, 2, 2, 6, 0};
    Transformer gradients = zeros_like(model), ignored = zeros_like(model);
    double loss = backward(model, tokens, gradients);

    Matrix P = softmax(model.forward({1, 4, 2, 2, 6}));
    double expected = 0.0;
    for (size_t i = 0; i < 5; i++) expected -= std::log(P[i][tokens[i + 1]]) / 5;
    check(std::abs(loss - expected) < 1e-12, "loss is the average cross-entropy");

    double largest_error = 0.0;
    size_t checked = 0;
    auto W = model.parameters(), G = gradients.parameters();
    for (size_t p = 0; p < W.size(); p++)
        for (size_t i = 0; i < W[p]->size(); i++)
            for (size_t j = 0; j < (*W[p])[i].size(); j++) {
                double& weight = (*W[p])[i][j];
                const double before = weight, small = 1e-5;
                weight = before + small;
                double up = backward(model, tokens, ignored);
                weight = before - small;
                double down = backward(model, tokens, ignored);
                weight = before;
                largest_error = std::max(largest_error, std::abs((up - down) / (2 * small) - (*G[p])[i][j]));
                checked++;
            }
    check(checked == model.parameter_count() && largest_error < 1e-7, "every gradient matches a measured one");

    Transformer twice = gradients;
    backward(model, tokens, twice);
    check(close(twice.embedding, scale(gradients.embedding, 2)), "gradients are added to the earlier ones");

    Transformer other({7, 6, 2, 1, 5});
    check(throws<std::invalid_argument>([&] { backward(model, tokens, other); }), "gradients need the same shape");
    check(throws<std::invalid_argument>([&] { backward(model, {1}, gradients); }), "one token is too few to train");
    check(throws<std::out_of_range>([&] { backward(model, {1, 7}, gradients); }), "training rejects unknown tokens");
}

// Two steps of one weight, compared with the formulas of the Adam paper written out.
static void test_adam() {
    Transformer model({3, 4, 2, 1, 5}, 2);
    Transformer gradients = zeros_like(model);
    const double start = model.embedding[1][2], other = model.embedding[0][0], rate = 0.01;
    Adam adam(model);

    gradients.embedding[1][2] = 0.5;
    adam.step(model, gradients, rate);
    check(std::abs(model.embedding[1][2] - (start - rate)) < 1e-8, "the first Adam step has the size of the learning rate");

    gradients.embedding[1][2] = -0.2;
    adam.step(model, gradients, rate);
    double m = (0.9 * 0.1 * 0.5 + 0.1 * -0.2) / (1 - 0.9 * 0.9);
    double v = (0.999 * 0.001 * 0.25 + 0.001 * 0.04) / (1 - 0.999 * 0.999);
    check(std::abs(model.embedding[1][2] - (start - rate - rate * m / std::sqrt(v))) < 1e-8, "the second Adam step");
    check(model.embedding[0][0] == other, "Adam leaves a weight without gradient alone");
}

static void test_training() {
    Transformer model({5, 16, 2, 2, 16}, 1);
    Adam adam(model);
    double first = 0.0, last = 0.0;
    for (int step = 0; step < 200; step++) {
        Transformer gradients = zeros_like(model);
        // The third token repeats the first one, so the model has to look back.
        last = 0.0;
        for (int a = 0; a < 4; a++) last += backward(model, {a, 4, a}, gradients) / 4;
        if (step == 0) first = last;
        adam.step(model, gradients, 0.003);
    }
    bool remembers = true;
    for (int a = 0; a < 4; a++) remembers = remembers && model.generate({a, 4}, 1).back() == a;
    check(last < first / 2, "training lowers the loss");
    check(remembers, "a trained model repeats an earlier token");
}

static void test_vocabulary() {
    Vocabulary vocabulary({"the", "cat", ".", "sat"});
    check(vocabulary.encode("  The cat\nsat. ") == std::vector<int>({0, 1, 3, 2}), "text to tokens");
    check(vocabulary.decode({0, 1, 3, 2}) == "the cat sat .", "tokens to text");
    check(vocabulary.encode(" ").empty(), "empty text gives no tokens");
    check(throws<std::invalid_argument>([&] { vocabulary.encode("the dog"); }), "unknown words are rejected");
    check(throws<std::out_of_range>([&] { vocabulary.decode({4}); }), "decode rejects unknown tokens");
    check(throws<std::invalid_argument>([] { Vocabulary({"a", "a"}); }), "a word cannot be there twice");
}

static void test_model_file() {
    Transformer model({3, 4, 2, 1, 5}, 9);
    Vocabulary vocabulary({"a", "b", "."});
    std::ostringstream file;
    save_model(file, model, vocabulary);

    std::istringstream input(file.str());
    SavedModel saved = load_model(input);
    check(saved.vocabulary.words() == vocabulary.words(), "a saved model keeps its words");
    check(close(saved.model.forward({0, 1, 2}), model.forward({0, 1, 2}), 0.0), "a saved model gives the same logits");

    std::ostringstream fixed;
    fixed << std::fixed;
    save_model(fixed, model, vocabulary);
    check(fixed.str() == file.str(), "the settings of the stream do not change the file");
    Transformer broken = model;
    broken.embedding[0][0] = std::nan("");
    check(throws<std::invalid_argument>([&] { std::ostringstream out; save_model(out, broken, vocabulary); }),
          "save rejects weights that are not numbers");

    auto rejected = [](const std::string& text) {
        return throws<std::runtime_error>([&] { std::istringstream in(text); load_model(in); });
    };
    check(rejected("hello"), "load rejects another file");
    check(rejected("tinytransformer 2\n"), "load rejects an unknown version");
    check(rejected("tinytransformer 1\n3 4 3 1 5\na b .\n"), "load rejects impossible sizes");
    check(rejected("tinytransformer 1\n999999999 4 2 1 5\n"), "load rejects very large sizes");
    check(rejected(file.str().substr(0, file.str().size() / 2)), "load rejects half a file");
    check(rejected(file.str() + "1.0\n"), "load rejects a file that is too long");
}

// The two parts of the story data must not share a color and thing pair, or the test would be too easy.
static void test_stories() {
    std::mt19937 rng(1);
    Vocabulary vocabulary(stories::words());
    bool separate = true, known = true;
    for (int i = 0; i < 2000; i++) {
        const bool test = i % 2 == 0;
        stories::Story story = stories::make(rng, test);
        for (const auto& word : story.words) known = known && vocabulary.contains(word);
        auto place_of = [](const std::vector<const char*>& list, const std::string& word) {
            return static_cast<size_t>(std::find(list.begin(), list.end(), word) - list.begin());
        };
        size_t color = place_of(stories::COLORS, story.words[3]), thing = place_of(stories::THINGS, story.words[4]);
        separate = separate && stories::held_out(color, thing) == test;
    }
    check(known, "every story word is in the vocabulary");
    check(separate, "test stories use pairs that are never trained");
}

int main() {
    test_attention_maps();
    test_sampling();
    test_gradients();
    test_adam();
    test_training();
    test_vocabulary();
    test_model_file();
    test_stories();
    test_matrix();
    test_layers();
    test_positional_encoding();
    test_attention();
    test_block_matches_numpy();
    test_model();
    std::cout << (failures ? "\nFAILED: " + std::to_string(failures) : std::string("\nAll checks passed")) << "\n";
    return failures ? 1 : 0;
}
