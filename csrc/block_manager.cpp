// KV cache block bookkeeping: allocation, reference counts, and prefix reuse.
//
// The cache is split into fixed size blocks of token positions. A sequence owns a list of blocks that
// need not be adjacent. A full block is identified by a hash of every token up to its end, so two
// sequences with the same prefix find the same block. Freed blocks keep their contents and stay
// reusable until they are needed, oldest first.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

class BlockManager {
 public:
  BlockManager(int num_blocks, int block_size) : block_size_(block_size), blocks_(num_blocks) {
    if (num_blocks <= 0 || block_size <= 0) throw std::invalid_argument("sizes must be positive");
    for (int b = 0; b < num_blocks; ++b) blocks_[b].where = free_.insert(free_.end(), b);
  }

  int num_free() const { return static_cast<int>(free_.size()); }
  int ref_count(int b) const { return blocks_.at(b).refs; }

  // Takes the least recently freed block. Returns -1 when none are left.
  int allocate() {
    if (free_.empty()) return -1;
    const int b = free_.front();
    free_.pop_front();
    Block& block = blocks_[b];
    if (block.hash != 0) {  // its old contents are about to be overwritten
      auto it = cached_.find(block.hash);
      if (it != cached_.end() && it->second == b) cached_.erase(it);
      block.hash = 0;
      block.tokens.clear();
    }
    block.refs = 1;
    return b;
  }

  void release(int b) {
    Block& block = blocks_.at(b);
    if (block.refs <= 0) throw std::logic_error("block released twice");
    if (--block.refs == 0) block.where = free_.insert(free_.end(), b);
  }

  // Longest run of cached full blocks that matches the start of `tokens`. Each one gains a reference.
  // At least one token is always left over, because the model must run to produce the next token.
  std::vector<int> match_prefix(const std::vector<int>& tokens) {
    std::vector<int> found;
    uint64_t parent = 0;
    const int usable = (static_cast<int>(tokens.size()) - 1) / block_size_;
    for (int i = 0; i < usable; ++i) {
      const auto begin = tokens.begin() + i * block_size_;
      const uint64_t h = hash(parent, &*begin);
      auto it = cached_.find(h);
      if (it == cached_.end() || blocks_[it->second].parent != parent ||
          !std::equal(begin, begin + block_size_, blocks_[it->second].tokens.begin()))
        break;
      Block& block = blocks_[it->second];
      if (block.refs++ == 0) free_.erase(block.where);
      found.push_back(it->second);
      parent = h;
    }
    return found;
  }

  // Publishes a block that has just been filled. Returns its hash, the parent of the next block.
  uint64_t seal(int b, uint64_t parent, const std::vector<int>& tokens) {
    if (static_cast<int>(tokens.size()) != block_size_) throw std::invalid_argument("block is not full");
    const uint64_t h = hash(parent, tokens.data());
    Block& block = blocks_.at(b);
    block.hash = h;
    block.parent = parent;
    block.tokens = tokens;
    cached_.emplace(h, b);  // keeps the first copy if the same prefix was filled twice
    return h;
  }

 private:
  struct Block {
    int refs = 0;
    uint64_t hash = 0, parent = 0;
    std::vector<int> tokens;
    std::list<int>::iterator where;
  };

  uint64_t hash(uint64_t h, const int* tokens) const {
    h ^= 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < block_size_; ++i) {
      h ^= static_cast<uint32_t>(tokens[i]);
      h *= 0xff51afd7ed558ccdull;
      h ^= h >> 32;
    }
    return h == 0 ? 1 : h;
  }

  int block_size_;
  std::vector<Block> blocks_;
  std::list<int> free_;
  std::unordered_map<uint64_t, int> cached_;
};

PYBIND11_MODULE(_blocks, m) {
  py::class_<BlockManager>(m, "BlockManager")
      .def(py::init<int, int>(), py::arg("num_blocks"), py::arg("block_size"))
      .def_property_readonly("num_free", &BlockManager::num_free)
      .def("ref_count", &BlockManager::ref_count)
      .def("allocate", &BlockManager::allocate)
      .def("release", &BlockManager::release)
      .def("match_prefix", &BlockManager::match_prefix)
      .def("seal", &BlockManager::seal);
}
