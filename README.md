![Apollume tinytransformer. A transformer written from scratch in C++17, to learn how each part works. Created by Zakariae Mrabet.](.github/images/banner.png)

# tinytransformer: a transformer from scratch in C++17

[Try it in your browser](https://tinytransformer.apollume.com/)

[![tests](https://github.com/Apollume-Labs/tinytransformer/actions/workflows/tests.yml/badge.svg)](https://github.com/Apollume-Labs/tinytransformer/actions/workflows/tests.yml)

A decoder-only transformer written from scratch in C++17, to learn how each part works. It uses only the standard library.

It covers matrix operations, causal multi-head attention, the feed-forward block, positional encoding, a KV cache, backpropagation, the Adam optimizer, sampling, and a small trained model that finishes short stories.

![The web page: for the text "sara found a red ball . she put the", the last word looks at "ball", and "ball" is the most likely next word.](.github/images/web-page.png)

## Build and run

You need `make` and a C++17 compiler (`g++` or `clang++`).

```bash
make                # builds libtinytransformer.a and the demo
./tinytransformer   # runs the demo
make test           # runs the tests
make sanitize       # runs the tests with memory checks
make train          # trains the story model again, in one to two minutes
make clean          # removes everything that was built
```

On Windows, use CMake: `cmake -S . -B build`, `cmake --build build`, then `ctest --test-dir build -C Debug`.

## The web page

The page runs the C++ code in your browser. It shows the attention of every head, the probability of each next word, and the same model before training. Your text stays in the page.

To build it you need [Emscripten](https://emscripten.org/docs/getting_started/downloads.html):

```bash
make web
python3 -m http.server --directory build/web
```

Then open http://localhost:8000.

## Use it in your code

```cpp
#include <tinytransformer/transformer.hpp>

// vocab_size, d_model, num_heads, num_layers, d_ff
tt::Transformer model({32, 16, 4, 2, 32}, /*seed=*/0);

tt::Matrix logits = model.forward({1, 2, 3});              // one row of 32 scores per token
std::vector<int> ids = model.generate({1, 2, 3}, 8);   // 8 new tokens, with the KV cache
```

The trained model:

```cpp
#include <fstream>
#include <iostream>
#include <tinytransformer/model_file.hpp>

std::ifstream file("models/stories.txt");
tt::SavedModel saved = tt::load_model(file);

tt::Sampler sampler(/*temperature=*/0.8, /*top_k=*/5, /*seed=*/1);
auto ids = saved.model.generate(saved.vocabulary.encode("sara found a"), 40, sampler,
                                saved.vocabulary.id("<end>"));
std::cout << saved.vocabulary.decode(ids);
```

With CMake, add it to your `CMakeLists.txt`:

```cmake
include(FetchContent)
FetchContent_Declare(tinytransformer
  GIT_REPOSITORY https://github.com/Apollume-Labs/tinytransformer
  GIT_TAG main)
FetchContent_MakeAvailable(tinytransformer)

target_link_libraries(your_program PRIVATE tinytransformer::tinytransformer)
```

Without CMake, compile with `-std=c++17 -I include` and link `libtinytransformer.a`.

Wrong shapes and unknown token ids raise `std::invalid_argument` or `std::out_of_range`.

## Architecture

```
token ids
  ──► embedding x sqrt(d_model)
  ──► + positional encoding
  ──► N blocks:
        causal multi-head attention  ──► add & layer norm
        linear ──► ReLU ──► linear   ──► add & layer norm
  ──► x embedding^T
  ──► logits (one score per vocabulary entry)
```

| Part | File |
|---|---|
| Matrix multiply, transpose, scale, add | `src/matrix.cpp` |
| Softmax, attention, causal mask | `src/attention.cpp` |
| Multi-head attention with learned projections | `src/multi_head.cpp` |
| Feed-forward, ReLU, layer norm | `src/feedforward.cpp` |
| Sinusoidal positional encoding | `src/positional_encoding.cpp` |
| KV cache | `src/kv_cache.cpp` |
| Block, complete model, generation | `src/transformer.cpp` |
| Temperature and top-k | `src/sampling.cpp` |
| Backpropagation and Adam | `src/training.cpp` |
| Words to tokens | `src/vocabulary.cpp` |
| Saving and loading | `src/model_file.cpp` |
| Training stories and training loop | `examples/stories.hpp`, `examples/train.cpp` |

## The KV cache

Without a cache, each new token means computing the keys and values of all earlier tokens again. The cache keeps them, so only the new token goes through the model:

```cpp
std::vector<tt::KVCache> caches(model.blocks.size());        // one per layer
tt::Matrix a = model.forward_cached({1, 2, 3}, caches);      // the prompt
tt::Matrix b = model.forward_cached({4}, caches);            // only the new token
```

The tests check that this gives the same logits as running all the tokens together.

## The story model

`models/stories.txt` has 17,792 weights: 2 layers, 4 heads, 32 numbers per word, 44 words. `make train` trains it on 48,000 stories. A program makes them at random, so some are repeated. An example:

> omar bought a blue key . he put the key in the drawer . lina wanted the key . she looked in the drawer . she found the blue key .

Many words are decided by an earlier part of the story: "she" or "he", the thing, the place and the color. In 1,000 new stories, the model got all of these words right. Before training it got none right in 200 stories. The new stories use color and thing pairs, such as "black key", that were never together in the training stories.

This is an easy task with a fixed kind of story. The model cannot write about anything else.

## How it is tested

`make test` checks every part. It compares every gradient with one measured by moving the weight a little. It also compares one complete block with numbers from a separate NumPy version ([`tests/reference.py`](tests/reference.py)). The tests run on Linux, Windows and macOS.

## Limits

This is a project to learn from. The code is tested, but it is not made to run large models for real users.

- Training uses one processor core. Tokens are whole words from a fixed list.
- Linear layers have no bias, and layer norm has no learned scale or shift.
- `Matrix` is a `std::vector` of rows of `double`. This is easy to read, but slow for large models.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and commit rules, and for good first contributions. Report security problems as described in [SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Reference

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017

## About

An open source project by [Apollume](https://apollume.com), an AI engineering studio. Created by [Zakariae Mrabet](https://github.com/zakarm).

More from Apollume: [CGLib](https://github.com/Apollume-Labs/CGLib), camera calibration and measuring on a flat surface, in Python.

## License

[MIT](LICENSE)
