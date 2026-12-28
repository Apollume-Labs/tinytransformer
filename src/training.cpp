#include "tinytransformer/training.hpp"
#include <cmath>
#include <numeric>
#include <stdexcept>

// Backpropagation, written by hand. In this file dX means "gradient of the loss with respect to X".
//
// One rule does most of the work. For Y = A B:   dA = dY B^T   and   dB = A^T dY.

namespace tt {

static void add_to(Matrix& total, const Matrix& part) { total = add(total, part); }

// Y = layer_norm(X). Moving one value also moves the mean and the standard deviation of its row.
static Matrix layer_norm_backward(const Matrix& X, const Matrix& dY) {
    Matrix dX = dY;
    for (size_t i = 0; i < X.size(); i++) {
        const auto& x = X[i];
        double n = x.size();
        double mean = std::accumulate(x.begin(), x.end(), 0.0) / n;

        double variance = 0.0, along = 0.0;  // along: the part of dY that only stretches the row
        for (size_t j = 0; j < x.size(); j++) {
            variance += (x[j] - mean) * (x[j] - mean) / n;
            along += dY[i][j] * (x[j] - mean);
        }
        double std_dev = std::sqrt(variance), divisor = std_dev + 1e-6;

        for (size_t j = 0; j < x.size(); j++) {
            double stretch = std_dev > 0.0 ? along * (x[j] - mean) / (n * std_dev * divisor) : 0.0;
            dX[i][j] = (dY[i][j] - stretch) / divisor;
        }
        double average = std::accumulate(dX[i].begin(), dX[i].end(), 0.0) / n;
        for (double& v : dX[i]) v -= average;
    }
    return dX;
}

// Y = feedforward(X, W1, W2)
static Matrix feedforward_backward(const Matrix& X, const Matrix& W1, const Matrix& W2, const Matrix& dY,
                                   Matrix& dW1, Matrix& dW2) {
    Matrix hidden = matmul(X, W1);
    Matrix d_hidden = matmul(dY, transpose(W2));
    for (size_t i = 0; i < hidden.size(); i++)
        for (size_t j = 0; j < hidden[i].size(); j++)
            if (hidden[i][j] <= 0.0) d_hidden[i][j] = 0.0;  // ReLU was off, so nothing passes

    add_to(dW2, matmul(transpose(relu(hidden)), dY));
    add_to(dW1, matmul(transpose(X), d_hidden));
    return matmul(d_hidden, transpose(W1));
}

// P = softmax(S), row by row
static Matrix softmax_backward(const Matrix& P, const Matrix& dP) {
    Matrix dS = P;
    for (size_t i = 0; i < P.size(); i++) {
        double average = std::inner_product(P[i].begin(), P[i].end(), dP[i].begin(), 0.0);
        for (size_t j = 0; j < P[i].size(); j++) dS[i][j] = P[i][j] * (dP[i][j] - average);
    }
    return dS;  // hidden positions have P = 0, so their gradient is 0
}

// Y = mha.forward(X, X, X, causal = true)
static Matrix attention_backward(const MultiHeadAttention& mha, const Matrix& X, const Matrix& dY,
                                 MultiHeadAttention& d_mha) {
    Matrix Q = matmul(X, mha.W_q), K = matmul(X, mha.W_k), V = matmul(X, mha.W_v);
    auto Q_heads = mha.split_heads(Q), K_heads = mha.split_heads(K), V_heads = mha.split_heads(V);
    auto dO_heads = mha.split_heads(matmul(dY, transpose(mha.W_o)));

    std::vector<Matrix> outputs, dQ_heads, dK_heads, dV_heads;
    double s = 1.0 / std::sqrt(mha.d_k);
    for (int h = 0; h < mha.num_heads; h++) {
        Matrix weights = attention_weights(Q_heads[h], K_heads[h], true);
        outputs.push_back(matmul(weights, V_heads[h]));

        Matrix d_weights = matmul(dO_heads[h], transpose(V_heads[h]));
        Matrix d_scores = scale(softmax_backward(weights, d_weights), s);
        dV_heads.push_back(matmul(transpose(weights), dO_heads[h]));
        dQ_heads.push_back(matmul(d_scores, K_heads[h]));
        dK_heads.push_back(matmul(transpose(d_scores), Q_heads[h]));
    }

    Matrix dQ = mha.concat_heads(dQ_heads), dK = mha.concat_heads(dK_heads), dV = mha.concat_heads(dV_heads);
    Matrix X_t = transpose(X);
    add_to(d_mha.W_o, matmul(transpose(mha.concat_heads(outputs)), dY));
    add_to(d_mha.W_q, matmul(X_t, dQ));
    add_to(d_mha.W_k, matmul(X_t, dK));
    add_to(d_mha.W_v, matmul(X_t, dV));

    // X was used three times, so its three gradients are added.
    return add(add(matmul(dQ, transpose(mha.W_q)), matmul(dK, transpose(mha.W_k))),
               matmul(dV, transpose(mha.W_v)));
}

// Y = block.forward(X)
static Matrix block_backward(const TransformerBlock& block, const Matrix& X, const Matrix& dY,
                             TransformerBlock& d_block) {
    Matrix sum1 = add(X, block.mha.forward(X, X, X, true));
    Matrix h = layer_norm(sum1);
    Matrix sum2 = add(h, feedforward(h, block.W1, block.W2));

    // "add" sends the same gradient to both of its inputs.
    Matrix d_sum2 = layer_norm_backward(sum2, dY);
    Matrix dh = add(d_sum2, feedforward_backward(h, block.W1, block.W2, d_sum2, d_block.W1, d_block.W2));
    Matrix d_sum1 = layer_norm_backward(sum1, dh);
    return add(d_sum1, attention_backward(block.mha, X, d_sum1, d_block.mha));
}

static void check_same_shape(const Transformer& a, const Transformer& b) {
    auto A = a.parameters(), B = b.parameters();
    bool same = A.size() == B.size();
    for (size_t i = 0; same && i < A.size(); i++)
        same = A[i]->size() == B[i]->size() && (*A[i])[0].size() == (*B[i])[0].size();
    if (!same) throw std::invalid_argument("training: the models have different shapes");
}

Transformer zeros_like(const Transformer& model) {
    Transformer result = model;
    for (Matrix* W : result.parameters())
        for (auto& row : *W) row.assign(row.size(), 0.0);
    return result;
}

double backward(const Transformer& model, const std::vector<int>& tokens, Transformer& gradients) {
    if (tokens.size() < 2) throw std::invalid_argument("training: at least two tokens are needed");
    check_same_shape(model, gradients);

    // Forward. The last token has no next token to predict, so it is only a target.
    std::vector<int> inputs(tokens.begin(), tokens.end() - 1);
    std::vector<Matrix> X = {add_positional_encoding(model.embed(inputs))};  // X[i] goes into block i
    for (const auto& block : model.blocks) X.push_back(block.forward(X.back()));
    Matrix P = softmax(matmul(X.back(), transpose(model.embedding)));

    // Loss: -log of the probability given to the right token. Its gradient on the logits is P - 1
    // for the right token, and P for all others.
    double n = inputs.size(), loss = 0.0;
    Matrix d_logits = scale(P, 1.0 / n);
    for (size_t i = 0; i < inputs.size(); i++) {
        int target = tokens.at(i + 1);
        if (target < 0 || target >= model.config.vocab_size)
            throw std::out_of_range("training: token id outside the vocabulary");
        loss -= std::log(P[i][target] + 1e-300) / n;
        d_logits[i][target] -= 1.0 / n;
    }

    // Backward. The embedding is used twice: at the end as the output layer, and at the start.
    add_to(gradients.embedding, matmul(transpose(d_logits), X.back()));
    Matrix dX = matmul(d_logits, model.embedding);
    for (size_t i = model.blocks.size(); i-- > 0;)
        dX = block_backward(model.blocks[i], X[i], dX, gradients.blocks[i]);
    for (size_t i = 0; i < inputs.size(); i++)
        for (size_t j = 0; j < dX[i].size(); j++)
            gradients.embedding[inputs[i]][j] += dX[i][j] * std::sqrt(model.config.d_model);
    return loss;
}

Adam::Adam(const Transformer& model) : mean(zeros_like(model)), variance(zeros_like(model)) {}

void Adam::step(Transformer& model, const Transformer& gradients, double learning_rate) {
    check_same_shape(model, gradients);
    check_same_shape(model, mean);
    const double beta1 = 0.9, beta2 = 0.999;
    steps++;
    // The averages start at zero, so they are too small at first. This corrects them.
    double fix1 = 1.0 - std::pow(beta1, steps), fix2 = 1.0 - std::pow(beta2, steps);

    auto W = model.parameters();
    auto G = gradients.parameters();
    auto M = mean.parameters(), V = variance.parameters();
    for (size_t p = 0; p < W.size(); p++)
        for (size_t i = 0; i < W[p]->size(); i++)
            for (size_t j = 0; j < (*W[p])[i].size(); j++) {
                double g = (*G[p])[i][j];
                double& m = (*M[p])[i][j];
                double& v = (*V[p])[i][j];
                m = beta1 * m + (1.0 - beta1) * g;
                v = beta2 * v + (1.0 - beta2) * g * g;
                (*W[p])[i][j] -= learning_rate * (m / fix1) / (std::sqrt(v / fix2) + 1e-8);
            }
}

}  // namespace tt
