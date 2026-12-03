#pragma once

#include <cstdint>
#include <vector>

#include <RocketSim.h>

#include "snapshot.hpp"

namespace agudo {

constexpr int ENTITY_COUNT = 42;
constexpr int ENTITY_DIM = 26;

// Token slot indices within [0, 42):
//   0      : Ego car
//   1      : Ball
//   2..3   : Teammates (up to 2; masked 0 if absent)
//   4..6   : Opponents (up to 3; masked 0 if absent)
//   7      : Global / Ego-mechanic context token
//   8..41  : 34 Boost pads (canonicalized to player's attacking +Y frame)
constexpr int SLOT_EGO = 0;
constexpr int SLOT_BALL = 1;
constexpr int SLOT_TEAMMATES_START = 2;
constexpr int MAX_TEAMMATES = 2;
constexpr int SLOT_OPPONENTS_START = 4;
constexpr int MAX_OPPONENTS = 3;
constexpr int SLOT_CONTEXT = 7;
constexpr int SLOT_PADS_START = 8;

// Build EntityObs for one player into flat contiguous buffers:
//   out_entities: [ENTITY_COUNT * ENTITY_DIM] (float32)
//   out_mask    : [ENTITY_COUNT] (uint8: 1 = valid, 0 = padded)
void build_entity_obs_for_player(
    int ego_idx,
    int num_players,
    const RocketSim::CarState* car_states,
    const RocketSim::Team* car_teams,
    const RocketSim::BallState& ball_state,
    const RocketSim::BoostPadState* pad_states,
    const BoostPadSymmetry& pad_sym,
    float* out_entities,
    uint8_t* out_mask);

// Convenience helper operating directly on an ArenaSnapshot (for unit tests / offline tools).
void build_entity_obs_from_snapshot(
    const ArenaSnapshot& snap,
    int ego_idx,
    const BoostPadSymmetry& pad_sym,
    float* out_entities,
    uint8_t* out_mask);

}  // namespace agudo
