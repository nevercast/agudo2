#pragma once

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <RocketSim.h>

namespace agudo {

constexpr int MAX_CARS = 6;
constexpr int NUM_BOOST_PADS = 34;

struct Vec3Pod {
    float x = 0.f;
    float y = 0.f;
    float z = 0.f;
};

struct Mat3Pod {
    Vec3Pod forward{};
    Vec3Pod right{};
    Vec3Pod up{};
};

struct ControlsPod {
    float throttle = 0.f;
    float steer = 0.f;
    float pitch = 0.f;
    float yaw = 0.f;
    float roll = 0.f;
    uint8_t jump = 0;
    uint8_t boost = 0;
    uint8_t handbrake = 0;
};

struct WheelSnapshot {
    float steer_angle = 0.f;
    float steering = 0.f;
    float engine_force = 0.f;
    float brake = 0.f;
    float lat_friction = 0.f;
    float long_friction = 0.f;
    float suspension_length = 0.f;
};

struct CarSnapshot {
    uint8_t team = 0;   // 0 = BLUE, 1 = ORANGE
    uint8_t active = 0;
    uint8_t is_on_ground = 1;
    uint8_t has_jumped = 0;
    uint8_t has_double_jumped = 0;
    uint8_t has_flipped = 0;
    uint8_t is_flipping = 0;
    uint8_t is_jumping = 0;
    uint8_t is_supersonic = 0;
    uint8_t is_auto_flipping = 0;
    uint8_t is_demoed = 0;
    uint8_t world_has_contact = 0;
    uint8_t wheels_with_contact[4] = {0, 0, 0, 0};

    Vec3Pod pos{};
    Vec3Pod vel{};
    Vec3Pod ang_vel{};
    Mat3Pod rot_mat{};

    Vec3Pod flip_rel_torque{};
    Vec3Pod world_contact_normal{};

    float jump_time = 0.f;
    float flip_time = 0.f;
    float air_time = 0.f;
    float air_time_since_jump = 0.f;
    float boost = 33.333333f;
    float time_spent_boosting = 0.f;
    float supersonic_time = 0.f;
    float handbrake_val = 0.f;
    float auto_flip_timer = 0.f;
    float auto_flip_torque_scale = 0.f;
    float demo_respawn_timer = 0.f;

    uint32_t car_contact_other_id = 0;
    float car_contact_cooldown_timer = 0.f;

    ControlsPod last_controls{};
    ControlsPod controls{};
    WheelSnapshot wheels[4]{};
    Vec3Pod vel_impulse_cache{};

    uint8_t ball_hit_valid = 0;
    Vec3Pod ball_hit_rel_pos{};
    Vec3Pod ball_hit_ball_pos{};
    Vec3Pod ball_hit_extra_vel{};
    uint64_t ball_hit_tick = 0;
    uint64_t ball_hit_extra_impulse_tick = 0;
};

struct BallSnapshot {
    Vec3Pod pos{};
    Vec3Pod vel{};
    Vec3Pod ang_vel{};
    Mat3Pod rot_mat{};
    float hs_y_target_dir = 0.f;
    float hs_cur_target_speed = 0.f;
    float hs_time_since_hit = 0.f;
};

struct BoostPadSnapshot {
    uint8_t is_active = 1;
    float cooldown = 0.f;
    uint32_t prev_locked_car_id = 0;
};

// Lossless POD snapshot of a RocketSim Soccar arena (up to 3v3 + 34 boost pads).
struct ArenaSnapshot {
    uint32_t version = 1;
    uint8_t num_blue = 0;
    uint8_t num_orange = 0;
    uint64_t tick_count = 0;
    BallSnapshot ball{};
    CarSnapshot cars[MAX_CARS]{};
    BoostPadSnapshot boost_pads[NUM_BOOST_PADS]{};
};

static_assert(std::is_trivially_copyable_v<ArenaSnapshot>, "ArenaSnapshot must be trivially copyable POD");

// Position-matched boost pad permutation maps for Soccar's 34 pads.
struct BoostPadSymmetry {
    std::array<int, NUM_BOOST_PADS> mirror_x{};
    std::array<int, NUM_BOOST_PADS> swap_teams{};
    std::array<Vec3Pod, NUM_BOOST_PADS> positions{};
    std::array<uint8_t, NUM_BOOST_PADS> is_big{};
};

// Computes exact nearest-pad symmetry maps directly from a Soccar Arena's pads.
const BoostPadSymmetry& get_soccar_pad_symmetry(const RocketSim::Arena& arena);

// Lazily initializes and returns the canonical Soccar 34-pad symmetry table (from RocketSim RLConst).
const BoostPadSymmetry& get_default_soccar_pad_symmetry();

// Capture full lossless snapshot from an Arena (ordered_cars: Blue[0..nb-1], Orange[0..no-1]).
ArenaSnapshot capture_snapshot(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars);

// Apply snapshot into an Arena with matching lineup size.
void apply_snapshot(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars,
    const ArenaSnapshot& snap);

// Exact left-right reflection across X = 0 (preserves right-handedness and pad correspondence).
ArenaSnapshot mirror_snapshot_left_right(
    const ArenaSnapshot& snap,
    const BoostPadSymmetry& pad_sym);

// Exact 180-degree Z-rotation + Blue<->Orange team swap.
ArenaSnapshot swap_snapshot_teams(
    const ArenaSnapshot& snap,
    const BoostPadSymmetry& pad_sym);

}  // namespace agudo
