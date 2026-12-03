#include "action_90v2.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace agudo {

namespace {
constexpr float kAutoFlipNormalZThreshold = std::numbers::sqrt2_v<float> / 2.f;
constexpr float kAutoFlipRollThreshold = 2.8f;
}  // namespace

const Action90V2& Action90V2::instance() {
    static const Action90V2 kInstance;
    return kInstance;
}

Action90V2::Action90V2() {
    constexpr float kBoolVals[] = {0.f, 1.f};
    constexpr float kTriVals[] = {-1.f, 0.f, 1.f};

    int idx = 0;

    // Ground actions (24)
    for (float throttle : kTriVals) {
        for (float steer : kTriVals) {
            for (float boost : kBoolVals) {
                for (float handbrake : kBoolVals) {
                    if (boost == 1.f && throttle != 1.f) {
                        continue;
                    }
                    actions_[idx++] = ActionTuple{
                        throttle, steer, 0.f, steer, 0.f, 0.f, boost, handbrake
                    };
                }
            }
        }
    }
    const int num_ground = idx;
    if (num_ground != NUM_GROUND_ACTIONS_90V2) {
        throw std::logic_error("Action90V2: unexpected ground action count");
    }

    // Aerial actions (66)
    for (float pitch : kTriVals) {
        for (float yaw : kTriVals) {
            for (float roll : kTriVals) {
                for (float jump : kBoolVals) {
                    for (float boost : kBoolVals) {
                        if (jump == 1.f && yaw != 0.f) {
                            continue;
                        }
                        if (pitch == 0.f && roll == 0.f && jump == 0.f) {
                            continue;
                        }
                        const float handbrake =
                            (jump == 1.f && (pitch != 0.f || yaw != 0.f || roll != 0.f)) ? 1.f : 0.f;
                        actions_[idx++] = ActionTuple{
                            boost, yaw, pitch, yaw, roll, jump, boost, handbrake
                        };
                    }
                }
            }
        }
    }
    if (idx != NUM_ACTIONS_90V2) {
        throw std::logic_error("Action90V2: unexpected total action count");
    }

    for (int i = 0; i < NUM_ACTIONS_90V2; ++i) {
        const auto& a = actions_[i];
        jump_mask_[i] = a.jump != 0.f ? 1 : 0;
        boost_mask_[i] = a.boost != 0.f ? 1 : 0;
        ground_mask_[i] = i < num_ground ? 1 : 0;
        if (i >= num_ground) {
            air_mask_[i] = (a.jump == 0.f) ? 1 : 0;
        } else {
            // DefaultAction90V2 fix: restore the 6 pitch=roll=jump=0 aerial actions
            // (non-handbrake, throttle == boost) from ground table: indices {6, 8, 10, 14, 18, 22}.
            air_mask_[i] = (a.throttle == a.boost && a.handbrake == 0.f) ? 1 : 0;
        }
    }

    // Precompute exact left-right mirror permutation table.
    for (int i = 0; i < NUM_ACTIONS_90V2; ++i) {
        ActionTuple target = actions_[i];
        target.steer = -target.steer;
        target.yaw = -target.yaw;
        target.roll = -target.roll;
        int match = -1;
        for (int j = 0; j < NUM_ACTIONS_90V2; ++j) {
            if (actions_[j] == target) {
                match = j;
                break;
            }
        }
        if (match < 0) {
            throw std::logic_error("Action90V2: missing mirrored action entry");
        }
        mirror_table_[i] = match;
    }
}

RocketSim::CarControls Action90V2::to_controls(int index) const {
    const auto& a = actions_[index];
    RocketSim::CarControls c{};
    c.throttle = a.throttle;
    c.steer = a.steer;
    c.pitch = a.pitch;
    c.yaw = a.yaw;
    c.roll = a.roll;
    c.jump = a.jump != 0.f;
    c.boost = a.boost != 0.f;
    c.handbrake = a.handbrake != 0.f;
    return c;
}

void Action90V2::write_action_mask(const RocketSim::CarState& car, uint8_t* out_mask90) const {
    const auto& base = car.isOnGround ? ground_mask_ : air_mask_;
    const bool no_boost = (car.boost <= 0.f);

    const bool auto_flip_eligible =
        car.worldContact.hasContact &&
        car.worldContact.contactNormal.z > kAutoFlipNormalZThreshold &&
        std::abs(RocketSim::Angle::FromRotMat(car.rotMat).roll) > kAutoFlipRollThreshold;
    const bool allow_jump = car.HasFlipOrJump() || auto_flip_eligible;

    for (int i = 0; i < NUM_ACTIONS_90V2; ++i) {
        uint8_t m = base[i];
        if (no_boost && boost_mask_[i]) {
            m = 0;
        }
        if (allow_jump && jump_mask_[i]) {
            m = 1;
        }
        // Exact operation order from AgudoActionParser.cpp / DefaultAction:
        // 1) ground/air base mask, 2) remove boostMask when boost == 0, 3) OR jumpMask when eligible.
        out_mask90[i] = m;
    }
}

}  // namespace agudo
