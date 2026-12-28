#pragma once
#include "tinytransformer/transformer.hpp"
#include "tinytransformer/vocabulary.hpp"
#include <iosfwd>

namespace tt {

// A model and the words it knows, as they are stored together in one file.
struct SavedModel {
    Vocabulary vocabulary;
    Transformer model;
};

// Writes plain text that you can open and read. With 17 digits the numbers come back exactly;
// fewer digits make a smaller file.
void save_model(std::ostream& out, const Transformer& model, const Vocabulary& vocabulary, int digits = 17);

// Throws std::runtime_error when the text is not a complete model file.
SavedModel load_model(std::istream& in);

}  // namespace tt
