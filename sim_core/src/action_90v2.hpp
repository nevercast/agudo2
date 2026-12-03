#pragma once

#include <array>
#include <cstdint>

#include <RocketSim.h>

namespace agudo {

constexpr int NUM_ACTIONS_90V2 = 90;
constexpr int NUM_GROUND_ACTIONS_90V2 = 24;

struct ActionTuple {
    float throttle = 0.f;
    float steer = 0.f;
    float pitch = 0.f;
    float yaw = 0.f;
    float roll = 0.f;
    float jump = 0.f;
    float boost = 0.f;
    float handbrake = 0.f;

    bool operator==(const ActionTuple& other) const = default;
};

// Exact port of Agudo's DefaultAction90V2:
// - 90-action table identical to RLGymCPP::DefaultAction (24 ground + 66 aerial).
// - Restores the 6 pitch=roll=jump=0 non-handbrake aerial actions from ground table:
//   indices {6, 8, 10, 14, 18, 22}.
// - Exact RocketSim auto-flip eligibility:
//   worldContact.hasContact && contactNormal.z > sqrt(2)/2 && |roll| > 2.8.
class Action90V2 {
public:
    static const Action90V2& instance();

    Action90V2();

    const ActionTuple& action(int index) const { return actions_[index]; }

    RocketSim::CarControls to_controls(int index) const;

    void write_action_mask(const RocketSim::CarState& car, uint8_t* out_mask90) const;

    // Exact left-right mirrored action index (negates steer, yaw, roll).
    int mirror_index(int index) const { return mirror_table_[index]; }

    const std::array<ActionTuple, NUM_ACTIONS_90V2>& actions() const { return actions_; }
    const std::array<uint8_t, NUM_ACTIONS_90V2>& ground_mask() const { return ground_mask_; }
    const std::array<uint8_t, NUM_ACTIONS_90V2>& air_mask() const { return air_mask_; }
    const std::array<uint8_t, NUM_ACTIONS_90V2>& jump_mask() const { return jump_mask_; }
    const std::array<uint8_t, NUM_ACTIONS_90V2>& boost_mask() const { return boost_mask_; }

private:
    std::array<ActionTuple, NUM_ACTIONS_90V2> actions_{};
    std::array<uint8_t, NUM_ACTIONS_90V2> ground_mask_{};
    std::array<uint8_t, NUM_ACTIONS_90V2> air_mask_{};
    std::array<uint8_t, NUM_ACTIONS_90V2> jump_mask_{};
    std::array<uint8_t, NUM_ACTIONS_90V2> boost_mask_{};
    std::array<int, NUM_ACTIONS_90V2> mirror_table_{};
};

}  // namespace agudo
