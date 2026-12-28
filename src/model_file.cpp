#include "tinytransformer/model_file.hpp"
#include <cmath>
#include <istream>
#include <limits>
#include <locale>
#include <ostream>
#include <stdexcept>

// The file, in this order, separated by spaces or new lines:
//   tinytransformer 1
//   vocab_size d_model num_heads num_layers d_ff
//   the words
//   every weight, in the order of Transformer::parameters()

namespace tt {

static const int FORMAT_VERSION = 1;
static const int MAX_SIZE = 4096;  // a damaged file must not ask for all the memory

void save_model(std::ostream& out, const Transformer& model, const Vocabulary& vocabulary, int digits) {
    const TransformerConfig& c = model.config;
    if (static_cast<int>(vocabulary.words().size()) != c.vocab_size)
        throw std::invalid_argument("save_model: the vocabulary and the model have different sizes");
    for (int size : {c.vocab_size, c.d_model, c.num_heads, c.num_layers, c.d_ff})
        if (size > MAX_SIZE) throw std::invalid_argument("save_model: the model is too large for this format");

    for (const Matrix* W : model.parameters())
        for (const auto& row : *W)
            for (double value : row)
                if (!std::isfinite(value)) throw std::invalid_argument("save_model: a weight is not a finite number");

    std::ios_base::fmtflags flags = out.flags(std::ios_base::dec);
    std::locale before = out.imbue(std::locale::classic());  // always "0.5", never "0,5"
    std::streamsize precision = out.precision(digits);

    out << "tinytransformer " << FORMAT_VERSION << "\n"
        << c.vocab_size << " " << c.d_model << " " << c.num_heads << " " << c.num_layers << " " << c.d_ff << "\n";
    for (const auto& word : vocabulary.words()) out << word << "\n";
    for (const Matrix* W : model.parameters())
        for (const auto& row : *W)
            for (size_t j = 0; j < row.size(); j++)
                // Values this small do nothing, and some standard libraries cannot read them back.
                out << (std::abs(row[j]) < std::numeric_limits<double>::min() ? 0.0 : row[j]) << (j + 1 < row.size() ? " " : "\n");

    out.precision(precision);
    out.imbue(before);
    out.flags(flags);
    if (!out) throw std::runtime_error("save_model: the model could not be written");
}

static SavedModel read_model(std::istream& in) {
    std::string name;
    int version = 0;
    if (!(in >> name >> version) || name != "tinytransformer")
        throw std::runtime_error("load_model: this is not a tinytransformer model");
    if (version != FORMAT_VERSION)
        throw std::runtime_error("load_model: unknown format version " + std::to_string(version));

    TransformerConfig c{};
    for (int* size : {&c.vocab_size, &c.d_model, &c.num_heads, &c.num_layers, &c.d_ff})
        if (!(in >> *size) || *size <= 0 || *size > MAX_SIZE)
            throw std::runtime_error("load_model: a size is missing or not possible");

    std::vector<std::string> words(c.vocab_size);
    for (auto& word : words)
        if (!(in >> word)) throw std::runtime_error("load_model: the file ends too early");

    // The weights are read before the model is made, so memory grows only with the real file.
    if (c.d_model % c.num_heads != 0) throw std::runtime_error("load_model: d_model must divide by num_heads");
    auto read_matrix = [&](int rows, int cols) {
        Matrix M;
        for (int i = 0; i < rows; i++) {
            std::vector<double> row;
            for (int j = 0; j < cols; j++) {
                double value;
                if (!(in >> value) || !std::isfinite(value))
                    throw std::runtime_error("load_model: a weight is missing or not a number");
                row.push_back(value);
            }
            M.push_back(row);
        }
        return M;
    };
    std::vector<Matrix> weights = {read_matrix(c.vocab_size, c.d_model)};
    for (int layer = 0; layer < c.num_layers; layer++) {
        for (int i = 0; i < 4; i++) weights.push_back(read_matrix(c.d_model, c.d_model));
        weights.push_back(read_matrix(c.d_model, c.d_ff));
        weights.push_back(read_matrix(c.d_ff, c.d_model));
    }
    if (in >> name) throw std::runtime_error("load_model: there is more in the file than one model");

    SavedModel saved{Vocabulary(words), Transformer(c)};
    auto parameters = saved.model.parameters();
    for (size_t i = 0; i < weights.size(); i++) *parameters[i] = weights[i];
    return saved;
}

SavedModel load_model(std::istream& in) {
    std::locale before = in.imbue(std::locale::classic());
    try {
        SavedModel saved = read_model(in);
        in.imbue(before);
        return saved;
    } catch (const std::invalid_argument& error) {  // for example, the same word twice
        in.imbue(before);
        throw std::runtime_error(std::string("load_model: ") + error.what());
    } catch (...) {
        in.imbue(before);
        throw;
    }
}

}  // namespace tt
