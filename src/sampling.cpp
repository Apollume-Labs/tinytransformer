#include "tinytransformer/sampling.hpp"
#include "tinytransformer/attention.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tt {

Sampler::Sampler(double temperature, int top_k, unsigned seed)
    : temperature(temperature), top_k(top_k), rng(seed) {
    if (!(temperature >= 0.0) || !std::isfinite(temperature))
        throw std::invalid_argument("Sampler: temperature must be zero or a positive number");
    if (top_k < 0) throw std::invalid_argument("Sampler: top_k must not be negative");
}

std::vector<double> Sampler::probabilities(const std::vector<double>& logits) const {
    if (logits.empty()) throw std::invalid_argument("Sampler: no logits");

    // Token ids, highest score first. Equal scores keep their order.
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });

    std::vector<double> result(logits.size(), 0.0);
    if (temperature == 0.0) {
        result[order[0]] = 1.0;
        return result;
    }

    size_t kept = top_k == 0 ? order.size() : std::min<size_t>(top_k, order.size());
    std::vector<double> scores;
    // The best score is subtracted first, so a very small temperature cannot give infinity - infinity.
    for (size_t i = 0; i < kept; i++) scores.push_back((logits[order[i]] - logits[order[0]]) / temperature);
    scores = softmax({scores})[0];
    for (size_t i = 0; i < kept; i++) result[order[i]] = scores[i];
    return result;
}

int Sampler::pick(const std::vector<double>& logits) {
    std::vector<double> p = probabilities(logits);
    // Scaled by hand: std::discrete_distribution gives different results on different compilers.
    double left = rng() / 4294967296.0;
    int last = 0;
    for (size_t i = 0; i < p.size(); i++) {
        if (p[i] == 0.0) continue;
        last = i;
        left -= p[i];
        if (left < 0.0) break;
    }
    return last;
}

}  // namespace tt
