#pragma once
#include "tinytransformer/matrix.hpp"

namespace tt {

Matrix softmax(const Matrix& A);
// softmax(Q K^T / sqrt(d_k)): how much each query looks at each key. Every row adds up to 1.
Matrix attention_weights(const Matrix& Q, const Matrix& K, bool causal = false);
// softmax(Q K^T / sqrt(d_k)) V. With causal = true, a token cannot see later tokens.
Matrix attention(const Matrix& Q, const Matrix& K, const Matrix& V, bool causal = false);

}  // namespace tt
