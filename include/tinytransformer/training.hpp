#pragma once
#include "tinytransformer/transformer.hpp"

namespace tt {

// A model of the same shape with every weight at zero, to collect gradients in.
Transformer zeros_like(const Transformer& model);

// Predicts each token from the ones before it. Returns the average loss (cross-entropy) and adds
// the gradient of that loss to `gradients`, which must have the shape of `model`.
double backward(const Transformer& model, const std::vector<int>& tokens, Transformer& gradients);

// The Adam optimizer (Kingma and Ba, 2015).
class Adam {
public:
    explicit Adam(const Transformer& model);

    // Moves the weights against the gradients, by about learning_rate at most.
    void step(Transformer& model, const Transformer& gradients, double learning_rate);

private:
    Transformer mean;      // running average of the gradients
    Transformer variance;  // running average of the squared gradients
    int steps = 0;
};

}  // namespace tt
