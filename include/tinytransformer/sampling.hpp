#pragma once
#include <random>
#include <vector>

namespace tt {

// Chooses the next token from one row of logits.
//
// temperature: 0 always takes the highest score. Low values stay close to it, high values take
//   more risks.
// top_k: only the k highest scores can be chosen. 0 means all of them.
class Sampler {
public:
    Sampler(double temperature, int top_k = 0, unsigned seed = 0);

    // The probability of each token after temperature and top_k.
    std::vector<double> probabilities(const std::vector<double>& logits) const;
    int pick(const std::vector<double>& logits);

private:
    double temperature;
    int top_k;
    std::mt19937 rng;
};

}  // namespace tt
