#pragma once
#include "tinytransformer/feedforward.hpp"
#include "tinytransformer/multi_head.hpp"
#include "tinytransformer/positional_encoding.hpp"
#include "tinytransformer/sampling.hpp"

namespace tt {

// One decoder block: attention -> add & norm -> feed-forward -> add & norm.
struct TransformerBlock {
    MultiHeadAttention mha;
    Matrix W1;  // d_model x d_ff
    Matrix W2;  // d_ff x d_model

    TransformerBlock(int num_heads, int d_model, int d_ff);

    Matrix forward(const Matrix& X, bool causal = true) const;
    Matrix forward_cached(const Matrix& X, KVCache& cache) const;
};

struct TransformerConfig {
    int vocab_size;
    int d_model;
    int num_heads;
    int num_layers;
    int d_ff;
};

// A decoder-only transformer: token ids in, one row of scores (logits) per token out.
// Weights start random. Train them with training.hpp, or read them with model_file.hpp.
struct Transformer {
    TransformerConfig config;
    Matrix embedding;  // vocab_size x d_model, also used as the output layer
    std::vector<TransformerBlock> blocks;

    Transformer(const TransformerConfig& config, unsigned seed = 0);

    Matrix embed(const std::vector<int>& tokens) const;
    Matrix forward(const std::vector<int>& tokens) const;

    // Runs only the new tokens. caches must hold one KVCache per layer.
    Matrix forward_cached(const std::vector<int>& tokens, std::vector<KVCache>& caches) const;

    // Adds the highest-scoring token, max_new_tokens times.
    std::vector<int> generate(std::vector<int> tokens, int max_new_tokens, bool use_cache = true) const;

    // Adds tokens picked by the sampler. Stops early after end_token, if it is given.
    std::vector<int> generate(std::vector<int> tokens, int max_new_tokens, Sampler& sampler,
                              int end_token = -1) const;

    // Attention weights as [layer][head][token][earlier token].
    std::vector<std::vector<Matrix>> attention_maps(const std::vector<int>& tokens) const;

    // Every weight matrix, always in the same order.
    std::vector<Matrix*> parameters();
    std::vector<const Matrix*> parameters() const;
    size_t parameter_count() const;
};

}  // namespace tt
