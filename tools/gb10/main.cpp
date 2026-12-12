#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/qwen4exp_model/reference.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

std::string GufoDevice();
namespace q = gufo::models::qwen4exp;

namespace {
// Exercise the same dispatch as inference with exact half scales, signed bytes,
// and incomplete four-row tiles. Integer products are exact in FP32 here.
void Diagnose() {
  std::cout << "CUDA " << GufoDevice() << " sm_121\n";
  std::mt19937 rng(121);
  for (int cols : {32, 256, 2048}) {
    for (int rows : {32, 33, 63, 128}) {
      std::vector<std::uint8_t> bytes(rows * (cols / 32) * 34);
      for (std::size_t i = 0; i < bytes.size(); i += 34) {
        std::uint16_t scale = (rng() & 1) ? 0x3800 : 0xbc00;
        std::memcpy(bytes.data() + i, &scale, 2);
        for (int j = 2; j < 34; ++j)
          bytes[i + j] = static_cast<std::uint8_t>(rng());
      }
      std::vector<float> x(cols), y(rows);
      for (auto& v : x)
        v = static_cast<int>(rng() % 17) - 8;
      q::TensorRef tensor{bytes.data(), gufo::core::GgmlType::kQ8_0,
                          static_cast<unsigned>(cols),
                          static_cast<unsigned>(rows)};
      q::cpu::MatVec(tensor, 0, x, y);
      for (int i = 0; i < rows; ++i)
        if (y[i] != q::cpu::DotRow(tensor, 0, i, x))
          throw std::runtime_error("CUDA Q8_0 mismatch");
    }
  }
  std::cout << "Q8_0 CUDA/CPU parity passed (12 shapes)\n";
}

int Generate(const std::string& path, const std::string& prompt,
             unsigned limit) {
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (!reader)
    throw std::runtime_error(error);
  auto weights = q::ModelWeights::Bind(*reader, &error);
  if (!weights)
    throw std::runtime_error(error);
  auto tokenizer =
      gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tokenizer)
    throw std::runtime_error(error);
  const auto& c = weights->config;
  std::unique_ptr<q::NgramTable> table;
  if (c.ple_layer >= 0) {
    const auto& t = weights->ple_table;
    table = q::NgramTable::Open(
        reader->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, &error);
    if (!table)
      throw std::runtime_error(error);
  }
  const auto ids = tokenizer->Encode(prompt);
  if (ids.empty() || ids.size() + limit > 32768)
    throw std::runtime_error("expected 1..32768 tokens including generation");
  q::ReferenceModel model(*weights, table.get(), ids.size() + limit);
  std::vector<float> logits(c.vocab_size);
  auto step = [&](std::uint32_t token, std::span<float> output) {
    if (!model.Step(token, output, {}, &error))
      throw std::runtime_error(error);
  };
  for (std::size_t i = 0; i + 1 < ids.size(); ++i)
    step(ids[i], {});
  auto token = ids.back();
  for (unsigned i = 0; i < limit; ++i) {
    step(token, logits);
    token = std::max_element(logits.begin(), logits.end()) - logits.begin();
    if (tokenizer->IsStopToken(token))
      break;
    std::cout << tokenizer->DecodeTokenCopy(token) << std::flush;
  }
  std::cout << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) try {
  const std::string command = argc > 1 ? argv[1] : "";
  if (command == "--version") {
    std::cout << "bai-gufo " GUFO_VERSION " (GB10 CUDA, hybrid)\n";
    return 0;
  }
  if (command == "diagnose") {
    Diagnose();
    return 0;
  }
  if (command == "--help" || command.empty()) {
    std::cout << "gufo --version | diagnose | generate --model FILE --prompt "
                 "TEXT [--generate N]\n";
    return 0;
  }
  std::string path, prompt;
  unsigned limit = 32;
  if (command != "generate" || argc % 2 != 0)
    throw std::runtime_error("invalid command, see --help");
  for (int i = 2; i < argc; i += 2) {
    const std::string key = argv[i], value = argv[i + 1];
    if (key == "--model")
      path = value;
    else if (key == "--prompt")
      prompt = value;
    else if (key == "--generate") {
      const auto end = value.data() + value.size();
      auto [pos, ec] = std::from_chars(value.data(), end, limit);
      if (ec != std::errc{} || pos != end || limit == 0 || limit > 32768)
        throw std::runtime_error("invalid generation length");
    } else
      throw std::runtime_error("unknown option: " + key);
  }
  if (path.empty() || prompt.empty())
    throw std::runtime_error("--model and --prompt are required");
  GufoDevice();
  return Generate(path, prompt, limit);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
