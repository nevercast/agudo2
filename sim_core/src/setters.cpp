#include "setters.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace agudo {

SetterPool::SetterPool()
    : snapshots_(std::make_shared<std::vector<ArenaSnapshot>>()) {}

void SetterPool::set_weights(const std::vector<float>& weights) {
    if (weights.size() != NUM_SETTER_MODES) {
        throw std::invalid_argument("set_setter_weights expects 3 floats: [kickoff, procedural, snapshot]");
    }
    float total = 0.f;
    for (float w : weights) {
        if (!std::isfinite(w) || w < 0.f) {
            throw std::invalid_argument("setter weights must be finite and non-negative");
        }
        total += w;
    }
    if (total <= 0.f) {
        throw std::invalid_argument("setter weights must sum to > 0");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (int i = 0; i < NUM_SETTER_MODES; ++i) {
        weights_[i] = weights[i] / total;
    }
}

std::array<float, NUM_SETTER_MODES> SetterPool::get_weights() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return weights_;
}

void SetterPool::push_snapshots(std::vector<ArenaSnapshot> snapshots) {
    auto next = std::make_shared<std::vector<ArenaSnapshot>>(std::move(snapshots));
    std::lock_guard<std::mutex> lock(mutex_);
    snapshots_ = std::move(next);
}

void SetterPool::clear_snapshots() {
    auto empty = std::make_shared<std::vector<ArenaSnapshot>>();
    std::lock_guard<std::mutex> lock(mutex_);
    snapshots_ = std::move(empty);
}

std::size_t SetterPool::snapshot_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshots_ ? snapshots_->size() : 0;
}

void SetterPool::apply_kickoff(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars,
    int team_size,
    std::mt19937_64& rng) {
    using namespace RocketSim::RLConst;

    // Deterministic Fisher-Yates shuffle over the 5 Soccar kickoff spawn locations.
    std::array<int, CAR_SPAWN_LOCATION_AMOUNT> order = {0, 1, 2, 3, 4};
    for (int i = CAR_SPAWN_LOCATION_AMOUNT - 1; i > 0; --i) {
        const int j = static_cast<int>(rng() % static_cast<uint64_t>(i + 1));
        std::swap(order[i], order[j]);
    }

    // ordered_cars: [0..team_size-1] = BLUE, [team_size..2*team_size-1] = ORANGE
    for (int slot = 0; slot < team_size; ++slot) {
        const CarSpawnPos& sp = CAR_SPAWN_LOCATIONS_SOCCAR[order[slot]];

        // Blue car
        {
            RocketSim::CarState cs{};
            cs.pos = RocketSim::Vec(sp.x, sp.y, CAR_SPAWN_REST_Z);
            cs.rotMat = RocketSim::Angle(sp.yawAng, 0.f, 0.f).ToRotMat();
            cs.isOnGround = true;
            cs.boost = BOOST_SPAWN_AMOUNT;
            ordered_cars[slot]->controls = RocketSim::CarControls{};
            ordered_cars[slot]->SetState(cs);
        }
        // Orange car (180-deg Z-rotated symmetric mirror)
        {
            RocketSim::CarState cs{};
            cs.pos = RocketSim::Vec(-sp.x, -sp.y, CAR_SPAWN_REST_Z);
            cs.rotMat = RocketSim::Angle(sp.yawAng + std::numbers::pi_v<float>, 0.f, 0.f).ToRotMat();
            cs.isOnGround = true;
            cs.boost = BOOST_SPAWN_AMOUNT;
            ordered_cars[team_size + slot]->controls = RocketSim::CarControls{};
            ordered_cars[team_size + slot]->SetState(cs);
        }
    }

    RocketSim::BallState bs{};
    bs.pos = RocketSim::Vec(0.f, 0.f, BALL_REST_Z);
    arena.ball->SetState(bs);

    for (RocketSim::BoostPad* pad : arena.GetBoostPads()) {
        pad->SetState(RocketSim::BoostPadState{});
    }
}

void SetterPool::apply_procedural(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars,
    int team_size,
    std::mt19937_64& rng) {
    auto uniform = [&](float lo, float hi) -> float {
        const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    };

    RocketSim::BallState bs{};
    bs.pos = RocketSim::Vec(uniform(-3200.f, 3200.f), uniform(-4000.f, 4000.f), uniform(110.f, 1400.f));
    bs.vel = RocketSim::Vec(uniform(-1500.f, 1500.f), uniform(-1500.f, 1500.f), uniform(-400.f, 600.f));
    bs.angVel = RocketSim::Vec(uniform(-3.f, 3.f), uniform(-3.f, 3.f), uniform(-3.f, 3.f));
    arena.ball->SetState(bs);

    const int n_players = 2 * team_size;
    for (int i = 0; i < n_players; ++i) {
        RocketSim::CarState cs{};
        const bool is_blue = i < team_size;
        const float y_lo = is_blue ? -4200.f : -1500.f;
        const float y_hi = is_blue ? 1500.f : 4200.f;
        cs.pos = RocketSim::Vec(uniform(-3200.f, 3200.f), uniform(y_lo, y_hi), RocketSim::RLConst::CAR_SPAWN_REST_Z);
        cs.vel = RocketSim::Vec(uniform(-1200.f, 1200.f), uniform(-1200.f, 1200.f), 0.f);
        cs.rotMat = RocketSim::Angle(uniform(-std::numbers::pi_v<float>, std::numbers::pi_v<float>), 0.f, 0.f).ToRotMat();
        cs.isOnGround = true;
        cs.boost = uniform(0.f, 100.f);
        ordered_cars[i]->controls = RocketSim::CarControls{};
        ordered_cars[i]->SetState(cs);
    }

    for (RocketSim::BoostPad* pad : arena.GetBoostPads()) {
        RocketSim::BoostPadState ps{};
        ps.isActive = (rng() & 1ULL) != 0 || !pad->config.isBig;
        ps.cooldown = ps.isActive ? 0.f : uniform(1.f, 8.f);
        pad->SetState(ps);
    }
}

void SetterPool::reset_arena(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars,
    int team_size,
    const BoostPadSymmetry& pad_sym,
    std::mt19937_64& rng) const {
    std::array<float, NUM_SETTER_MODES> w;
    std::shared_ptr<const std::vector<ArenaSnapshot>> snaps;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        w = weights_;
        snaps = snapshots_;
    }

    const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
    int mode = SETTER_KICKOFF;
    if (u < w[SETTER_KICKOFF]) {
        mode = SETTER_KICKOFF;
    } else if (u < w[SETTER_KICKOFF] + w[SETTER_PROCEDURAL]) {
        mode = SETTER_PROCEDURAL;
    } else {
        mode = SETTER_SNAPSHOT;
    }

    if (mode == SETTER_SNAPSHOT && snaps && !snaps->empty()) {
        const std::size_t idx = static_cast<std::size_t>(rng() % snaps->size());
        ArenaSnapshot snap = (*snaps)[idx];
        if (snap.num_blue == team_size && snap.num_orange == team_size) {
            // Randomly apply exact left-right mirror and/or team swap for symmetry balance.
            const uint64_t sym_bits = rng();
            if (sym_bits & 1ULL) {
                snap = mirror_snapshot_left_right(snap, pad_sym);
            }
            if (sym_bits & 2ULL) {
                snap = swap_snapshot_teams(snap, pad_sym);
            }
            apply_snapshot(arena, ordered_cars, snap);
            return;
        }
    }

    if (mode == SETTER_PROCEDURAL) {
        apply_procedural(arena, ordered_cars, team_size, rng);
    } else {
        apply_kickoff(arena, ordered_cars, team_size, rng);
    }
}

}  // namespace agudo
