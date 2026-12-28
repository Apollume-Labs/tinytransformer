// Trains the small story model that the web page uses, tests it, and writes it to a file.
//   ./tt_train models/stories.txt
#include "stories.hpp"
#include "tinytransformer/model_file.hpp"
#include "tinytransformer/training.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>

using namespace tt;

static std::vector<int> to_tokens(const stories::Story& story, const Vocabulary& vocabulary) {
    std::vector<int> tokens;
    for (const auto& word : story.words) tokens.push_back(vocabulary.id(word));
    return tokens;
}

// Of the words that are decided by the story so far, the part that the model gets right.
// The stories use color and thing pairs that the model never saw together.
static double recall_accuracy(const Transformer& model, const Vocabulary& vocabulary, int count) {
    std::mt19937 rng(12345);
    int right = 0, total = 0;
    for (int n = 0; n < count; n++) {
        stories::Story story = stories::make(rng, /*test=*/true);
        std::vector<int> tokens = to_tokens(story, vocabulary);
        Matrix logits = model.forward(tokens);
        for (size_t position : story.decided) {
            const auto& row = logits[position - 1];
            int best = std::max_element(row.begin(), row.end()) - row.begin();
            right += best == tokens[position];
            total++;
        }
    }
    return static_cast<double>(right) / total;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: tt_train OUTPUT_FILE [STEPS]\n";
        return 2;
    }
    const int steps = argc == 3 ? std::atoi(argv[2]) : 3000, batch = 16;
    if (steps <= 0) {
        std::cerr << "STEPS must be a positive number\n";
        return 2;
    }

    Vocabulary vocabulary(stories::words());
    const int vocab_size = vocabulary.words().size();
    Transformer model({vocab_size, /*d_model=*/32, /*num_heads=*/4, /*num_layers=*/2, /*d_ff=*/64}, /*seed=*/1);
    std::cout << model.parameter_count() << " weights, " << steps << " steps of " << batch << " stories\n"
              << "recall before training: " << 100 * recall_accuracy(model, vocabulary, 200) << "%\n";

    Adam adam(model);
    std::mt19937 rng(1);
    for (int step = 1; step <= steps; step++) {
        Transformer gradients = zeros_like(model);
        double loss = 0.0;
        for (int n = 0; n < batch; n++)
            loss += backward(model, to_tokens(stories::make(rng, /*test=*/false), vocabulary), gradients) / batch;
        for (Matrix* G : gradients.parameters()) *G = scale(*G, 1.0 / batch);

        // The learning rate rises for 200 steps, then falls to zero.
        double progress = static_cast<double>(step) / steps;
        double rate = 3e-3 * std::min(1.0, step / 200.0) * (0.5 + 0.5 * std::cos(3.14159265358979 * progress));
        adam.step(model, gradients, rate);
        if (step == 1 || step % 250 == 0) std::cout << "step " << step << "  loss " << loss << std::endl;
    }

    std::cout << "recall on 1000 new stories: " << 100 * recall_accuracy(model, vocabulary, 1000) << "%\n";
    std::ofstream file(argv[1], std::ios::binary);
    if (!file) {
        std::cerr << "cannot write " << argv[1] << "\n";
        return 1;
    }
    save_model(file, model, vocabulary, /*digits=*/5);
    std::cout << "saved to " << argv[1] << "\n";
    return 0;
}
