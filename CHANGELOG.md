# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## Unreleased

- Training: `tt::backward` computes every gradient by hand, and `tt::Adam` changes the weights
- `tt::Sampler`: temperature and top-k for `Transformer::generate`, with an optional end token
- `tt::Vocabulary`, `tt::save_model` and `tt::load_model`: text to tokens, and models in a readable text file
- `Transformer::attention_maps`: how much each token looks at each earlier token
- `models/stories.txt`: a small trained model, and `make train` to train it again
- A web page that runs the C++ code in the browser and shows the attention of every head (`make web`)

## 0.1.0

First release.

- Matrix operations, causal multi-head attention, feed-forward block, layer norm and positional encoding
- KV cache that gives the same result as the full pass
- `tt::Transformer`: embedding, blocks, logits and greedy generation, with random weights
- Everything is in the namespace `tt`, and headers are under `tinytransformer/`
- Builds with Make or CMake, and can be installed with CMake
