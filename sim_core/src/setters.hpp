#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <vector>

#include <RocketSim.h>

#include "snapshot.hpp"

namespace agudo {

// Deterministic SplitMix64 helper for per-arena PRNG seeding.
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Setter indices for weights vector: [kickoff, procedural, snapshot].
enum SetterMode : int {
    SETTER_KICKOFF = 0,
    SETTER_PROCEDURAL = 1,
    SETTER_SNAPSHOT = 2,
    NUM_SETTER_MODES = 3,
};

// Shared immutable snapshot pool + weights, read lock-free via atomic/shared_ptr swap
// or cheap mutex snapshot copy at reset time.
class SetterPool {
public:
    SetterPool();

    void set_weights(const std::vector<float>& weights);
    std::array<float, NUM_SETTER_MODES> get_weights() const;

    void push_snapshots(std::vector<ArenaSnapshot> snapshots);
    void clear_snapshots();
    std::size_t snapshot_count() const;

    // Reset arena deterministically using per-arena RNG.
    void reset_arena(
        RocketSim::Arena& arena,
        const std::vector<RocketSim::Car*>& ordered_cars,
        int team_size,
        const BoostPadSymmetry& pad_sym,
        std::mt19937_64& rng) const;

private:
    static void apply_kickoff(
        RocketSim::Arena& arena,
        const std::vector<RocketSim::Car*>& ordered_cars,
        int team_size,
        std::mt19937_64& rng);

    static void apply_procedural(
        RocketSim::Arena& arena,
        const std::vector<RocketSim::Car*>& ordered_cars,
        int team_size,
        std::mt19937_64& rng);

    mutable std::mutex mutex_;
    std::array<float, NUM_SETTER_MODES> weights_{1.f, 0.f, 0.f};
    std::shared_ptr<const std::vector<ArenaSnapshot>> snapshots_;
};

}  // namespace agudo
