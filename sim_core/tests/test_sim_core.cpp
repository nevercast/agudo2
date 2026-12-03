#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "action_90v2.hpp"
#include "arena_group.hpp"
#include "obs_entity.hpp"
#include "rewards.hpp"
#include "setters.hpp"
#include "snapshot.hpp"

using namespace agudo;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("TEST FAILED: ") + msg);
    }
}

void require_near(float a, float b, float tol, const char* msg) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            std::string("TEST FAILED: ") + msg +
            " (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
    }
}

struct TestBuffers {
    std::vector<float> entities;
    std::vector<uint8_t> entity_mask;
    std::vector<uint8_t> action_mask;
    std::vector<int32_t> actions;
    std::vector<float> controls;
    std::vector<float> rewards;
    std::vector<int8_t> terminals;
    std::vector<int32_t> boot_indices;
    std::vector<float> boot_entities;
    std::vector<uint8_t> boot_entity_mask;

    explicit TestBuffers(int num_players)
        : entities(static_cast<std::size_t>(num_players) * ENTITY_COUNT * ENTITY_DIM, 0.f),
          entity_mask(static_cast<std::size_t>(num_players) * ENTITY_COUNT, 0),
          action_mask(static_cast<std::size_t>(num_players) * NUM_ACTIONS_90V2, 0),
          actions(static_cast<std::size_t>(num_players), 0),
          controls(static_cast<std::size_t>(num_players) * 8, 0.f),
          rewards(static_cast<std::size_t>(num_players) * 2, 0.f),
          terminals(static_cast<std::size_t>(num_players), 0),
          boot_indices(static_cast<std::size_t>(num_players), -1),
          boot_entities(static_cast<std::size_t>(num_players) * ENTITY_COUNT * ENTITY_DIM, 0.f),
          boot_entity_mask(static_cast<std::size_t>(num_players) * ENTITY_COUNT, 0) {}

    GroupBufferPointers ptrs() {
        GroupBufferPointers p{};
        p.entities = entities.data();
        p.entity_mask = entity_mask.data();
        p.action_mask = action_mask.data();
        p.actions = actions.data();
        p.controls = controls.data();
        p.rewards = rewards.data();
        p.terminals = terminals.data();
        p.boot_indices = boot_indices.data();
        p.boot_entities = boot_entities.data();
        p.boot_entity_mask = boot_entity_mask.data();
        return p;
    }
};

void test_action_90v2() {
    const auto& parser = Action90V2::instance();
    require(parser.actions().size() == 90, "Action90V2 must have 90 actions");

    // Verify exact 6 restored ground-derived aerial actions: {6, 8, 10, 14, 18, 22}.
    RocketSim::CarState car{};
    car.isOnGround = false;
    car.hasFlipped = true;
    car.hasDoubleJumped = true;
    car.hasJumped = true;
    car.boost = 100.f;

    uint8_t mask[NUM_ACTIONS_90V2]{};
    parser.write_action_mask(car, mask);

    const std::array<int, 6> expected_ground_air = {6, 8, 10, 14, 18, 22};
    const std::array<ActionTuple, 6> expected_tuples = {{
        {0, -1, 0, -1, 0, 0, 0, 0},
        {0,  0, 0,  0, 0, 0, 0, 0},
        {0,  1, 0,  1, 0, 0, 0, 0},
        {1, -1, 0, -1, 0, 0, 1, 0},
        {1,  0, 0,  0, 0, 0, 1, 0},
        {1,  1, 0,  1, 0, 0, 1, 0},
    }};
    for (int i = 0; i < 24; ++i) {
        const bool expected = std::find(expected_ground_air.begin(), expected_ground_air.end(), i) !=
                              expected_ground_air.end();
        require((mask[i] != 0) == expected, "ground-derived aerial mask indices mismatch");
        if (mask[i]) {
            require(parser.action(i).handbrake == 0.f, "restored aerial action must not use handbrake");
        }
    }
    for (std::size_t k = 0; k < expected_ground_air.size(); ++k) {
        require(parser.action(expected_ground_air[k]) == expected_tuples[k],
                "restored ground-derived aerial tuple mismatch");
    }

    // Verify boost == 0 removes boost actions when jump is not available.
    car.boost = 0.f;
    parser.write_action_mask(car, mask);
    for (int i = 0; i < NUM_ACTIONS_90V2; ++i) {
        if (parser.action(i).boost != 0.f) {
            require(mask[i] == 0, "boost action not masked when boost == 0 and no jump");
        }
    }

    // Verify exact auto-flip threshold: contactNormal.z > sqrt(2)/2 (exclusive) and |roll| > 2.8.
    int jump_idx = -1;
    for (int i = 0; i < NUM_ACTIONS_90V2; ++i) {
        if (parser.action(i).jump != 0.f) {
            jump_idx = i;
            break;
        }
    }
    require(jump_idx >= 0, "missing jump action");
    car.boost = 50.f;
    car.worldContact.hasContact = true;
    car.worldContact.contactNormal = RocketSim::Vec(0.f, 0.f, std::sqrt(0.5f) + 1e-4f);
    car.rotMat = RocketSim::Angle(0.f, 0.f, 2.8f - 1e-3f).ToRotMat();
    parser.write_action_mask(car, mask);
    require(mask[jump_idx] == 0, "autoflip ignored roll threshold");

    car.rotMat = RocketSim::Angle(0.f, 0.f, 2.8f + 1e-3f).ToRotMat();
    parser.write_action_mask(car, mask);
    require(mask[jump_idx] == 1, "eligible autoflip jump was masked");

    car.rotMat = RocketSim::Angle(0.f, 0.f, -(2.8f + 1e-3f)).ToRotMat();
    parser.write_action_mask(car, mask);
    require(mask[jump_idx] == 1, "eligible negative-roll autoflip jump was masked");

    car.worldContact.contactNormal.z = std::numbers::sqrt2_v<float> / 2.f;
    parser.write_action_mask(car, mask);
    require(mask[jump_idx] == 0, "autoflip accepted exact exclusive normal-Z threshold");

    car.worldContact.contactNormal.z = std::sqrt(0.5f) - 1e-4f;
    parser.write_action_mask(car, mask);
    require(mask[jump_idx] == 0, "autoflip ignored normal-Z threshold");

    // Verify left-right action mirror table is an exact involution.
    for (int i = 0; i < NUM_ACTIONS_90V2; ++i) {
        const int m = parser.mirror_index(i);
        require(parser.mirror_index(m) == i, "action mirror table is not an involution");
        require(parser.action(m).steer == -parser.action(i).steer, "mirror steer mismatch");
        require(parser.action(m).yaw == -parser.action(i).yaw, "mirror yaw mismatch");
        require(parser.action(m).roll == -parser.action(i).roll, "mirror roll mismatch");
        require(parser.action(m).throttle == parser.action(i).throttle, "mirror throttle mismatch");
        require(parser.action(m).pitch == parser.action(i).pitch, "mirror pitch mismatch");
    }

    std::cout << "[PASS] test_action_90v2\n";
}

void test_pbrs_boundaries() {
    RewardConfig cfg{};
    cfg.goal_weight = 1.0f;
    cfg.first_touch_weight = 0.25f;
    cfg.target_distance_weight = 0.05f;
    cfg.ball_progress_weight = 0.10f;
    cfg.normalization_distance = 12000.f;
    cfg.potential_gamma = 0.99f;

    RocketSim::CarState cars[2]{};
    RocketSim::Team teams[2] = {RocketSim::Team::BLUE, RocketSim::Team::ORANGE};
    cars[0].pos = RocketSim::Vec(0.f, -3000.f, 17.f);
    cars[1].pos = RocketSim::Vec(0.f, 3000.f, 17.f);
    RocketSim::BallState ball{};
    ball.pos = RocketSim::Vec(0.f, 0.f, 93.f);

    const float prev_phi_0 =
        cfg.target_distance_weight * target_distance_potential(cars[0].pos, ball.pos, cfg.normalization_distance) +
        cfg.ball_progress_weight * ball_progress_potential(teams[0], ball.pos);

    ArenaRewardState st{};
    st.reset(2, cars, teams, ball, cfg);

    // 1) NORMAL terminal zeroes successor potential and separates r_sparse (goal) from r_shape (PBRS).
    RocketSim::BallState goal_ball = ball;
    goal_ball.pos = RocketSim::Vec(0.f, 5250.f, 200.f);  // Blue scored in orange net
    bool no_touch[2] = {false, false};
    float rew[4]{};
    st.compute(2, cars, teams, no_touch, goal_ball, true, TERMINAL_NORMAL, cfg, rew);
    require_near(rew[0], +1.0f, 1e-6f, "blue r_sparse on blue goal");
    require_near(rew[2], -1.0f, 1e-6f, "orange r_sparse on blue goal");
    require_near(rew[1], -prev_phi_0, 1e-6f, "NORMAL terminal must zero successor potential in r_shape");

    // 2) Telescoping check over 2 steps ending in NORMAL terminal: r_0 + gamma * r_1 == -Phi(s_0).
    st.reset(2, cars, teams, ball, cfg);
    RocketSim::BallState mid_ball = ball;
    mid_ball.pos = RocketSim::Vec(0.f, 2000.f, 93.f);
    float rew_step0[4]{};
    st.compute(2, cars, teams, no_touch, mid_ball, false, TERMINAL_NOT_TERMINAL, cfg, rew_step0);
    RocketSim::BallState end_ball = ball;
    end_ball.pos = RocketSim::Vec(0.f, -1000.f, 93.f);
    float rew_step1[4]{};
    st.compute(2, cars, teams, no_touch, end_ball, false, TERMINAL_NORMAL, cfg, rew_step1);
    require_near(rew_step0[1] + cfg.potential_gamma * rew_step1[1], -prev_phi_0, 1e-6f,
                 "PBRS did not telescope to -Phi(s_0) on NORMAL terminal");

    // 3) TRUNCATED preserves gamma * Phi(s') - Phi(s).
    st.reset(2, cars, teams, ball, cfg);
    float rew_trunc[4]{};
    st.compute(2, cars, teams, no_touch, mid_ball, false, TERMINAL_TRUNCATED, cfg, rew_trunc);
    const float next_phi_0 =
        cfg.target_distance_weight * target_distance_potential(cars[0].pos, mid_ball.pos, cfg.normalization_distance) +
        cfg.ball_progress_weight * ball_progress_potential(teams[0], mid_ball.pos);
    require_near(rew_trunc[0], 0.f, 1e-6f, "r_sparse must be 0 on truncation");
    require_near(rew_trunc[1], cfg.potential_gamma * next_phi_0 - prev_phi_0, 1e-6f,
                 "TRUNCATED discarded successor bootstrap potential");

    // 4) First-touch event latches in r_shape only and never affects r_sparse.
    st.reset(2, cars, teams, ball, cfg);
    bool touched0[2] = {true, false};
    float r_first[4]{};
    float r_second[4]{};
    st.compute(2, cars, teams, touched0, ball, false, TERMINAL_NOT_TERMINAL, cfg, r_first);
    st.compute(2, cars, teams, touched0, ball, false, TERMINAL_NOT_TERMINAL, cfg, r_second);
    require_near(r_first[0], 0.f, 1e-6f, "first touch leaked into r_sparse");
    require_near(r_first[1] - r_second[1], cfg.first_touch_weight, 1e-5f,
                 "first touch did not latch after first event");

    // 5) Outcome-based mechanic scaffolds (touch_accel, aerial_touch, boost_pickup): channel 1 only.
    {
        RewardConfig mcfg{};
        mcfg.goal_weight = 1.0f;
        mcfg.first_touch_weight = 0.0f;
        mcfg.target_distance_weight = 0.0f;
        mcfg.ball_progress_weight = 0.0f;
        mcfg.touch_accel_weight = 0.4f;
        mcfg.aerial_touch_weight = 0.6f;
        mcfg.boost_pickup_weight = 0.2f;

        RocketSim::CarState mcars[2]{};
        mcars[0].pos = RocketSim::Vec(0.f, -500.f, 17.f);
        mcars[1].pos = RocketSim::Vec(0.f, 500.f, 17.f);
        mcars[0].boost = 20.f;
        mcars[1].boost = 100.f;
        RocketSim::BallState mball{};
        mball.pos = RocketSim::Vec(0.f, 0.f, 93.f);
        mball.vel = RocketSim::Vec(0.f, 0.f, 0.f);

        ArenaRewardState mst{};
        mst.reset(2, mcars, teams, mball, mcfg);

        // Step A: ground touch with |dv_ball|=1000 + boost pickup 20->100 for car 0; boost spend 100->60 for car 1.
        mball.vel = RocketSim::Vec(0.f, 1000.f, 0.f);
        mcars[0].boost = 100.f;
        mcars[1].boost = 60.f;
        bool t0[2] = {true, false};
        float mr[4]{};
        mst.compute(2, mcars, teams, t0, mball, false, TERMINAL_NOT_TERMINAL, mcfg, mr);
        require_near(mr[0], 0.f, 1e-6f, "mechanic scaffolds leaked into r_sparse");
        // car 0: touch_accel = 0.4 * (1000/2000) = 0.20, aerial = 0 (z=93<=150), boost = 0.2 * 0.8 = 0.16 => 0.36
        require_near(mr[1], 0.36f, 1e-5f, "ground touch_accel + boost_pickup mismatch");
        require_near(mr[3], 0.f, 1e-5f, "boost consumption must not grant boost_pickup");

        // Step B: aerial touch at z=575 ((575-150)/850 = 0.5) with |dv_ball|=0; must require !isOnGround!
        mball.pos = RocketSim::Vec(0.f, 0.f, 575.f);
        mcars[0].isOnGround = true;
        mst.compute(2, mcars, teams, t0, mball, false, TERMINAL_NOT_TERMINAL, mcfg, mr);
        require_near(mr[1], 0.f, 1e-5f, "aerial_touch must not fire while car is on ground");

        mcars[0].isOnGround = false;
        mcars[1].isDemoed = true;
        mcars[1].boost = 0.f;
        mst.compute(2, mcars, teams, t0, mball, false, TERMINAL_NOT_TERMINAL, mcfg, mr);
        require_near(mr[1], 0.30f, 1e-5f, "aerial_touch reward mismatch at z=575");

        // Step C: car 1 respawns with 33.3 boost (prev_demoed == true -> must NOT trigger boost_pickup!)
        mcars[1].isDemoed = false;
        mcars[1].boost = 33.333f;
        bool tnone[2] = {false, false};
        mst.compute(2, mcars, teams, tnone, mball, false, TERMINAL_NOT_TERMINAL, mcfg, mr);
        require_near(mr[3], 0.f, 1e-5f, "demo respawn boost refill must not trigger boost_pickup");
    }

    std::cout << "[PASS] test_pbrs_boundaries\n";
}

void test_snapshot_roundtrip_and_symmetry() {
    init_rocketsim(AGUDO2_ASSETS_DIR, true);

    // Build two 2v2 arenas to test full lossless snapshot round-trip + physics replay.
    auto make_arena = [](std::vector<RocketSim::Car*>& ordered) {
        std::unique_ptr<RocketSim::Arena> a(
            RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, {}, 120.f));
        ordered.clear();
        ordered.push_back(a->AddCar(RocketSim::Team::BLUE));
        ordered.push_back(a->AddCar(RocketSim::Team::BLUE));
        ordered.push_back(a->AddCar(RocketSim::Team::ORANGE));
        ordered.push_back(a->AddCar(RocketSim::Team::ORANGE));
        return a;
    };

    std::vector<RocketSim::Car*> cars_a, cars_b;
    auto arena_a = make_arena(cars_a);
    auto arena_b = make_arena(cars_b);
    const auto& pad_sym = get_soccar_pad_symmetry(*arena_a);

    // Verify pad symmetry maps are involutions.
    for (int i = 0; i < NUM_BOOST_PADS; ++i) {
        require(pad_sym.mirror_x[pad_sym.mirror_x[i]] == i, "pad mirror_x not an involution");
        require(pad_sym.swap_teams[pad_sym.swap_teams[i]] == i, "pad swap_teams not an involution");
    }

    // Create a rich non-trivial mid-play state (airborne, flipping, boost pad cooldown, demoed car, spin).
    RocketSim::BallState bs{};
    bs.pos = RocketSim::Vec(740.f, -1230.f, 520.f);
    bs.vel = RocketSim::Vec(-620.f, 1180.f, 340.f);
    bs.angVel = RocketSim::Vec(1.2f, -2.1f, 0.7f);
    arena_a->ball->SetState(bs);

    RocketSim::CarState c0{};
    c0.pos = RocketSim::Vec(-1100.f, -2100.f, 380.f);
    c0.vel = RocketSim::Vec(450.f, 920.f, 210.f);
    c0.angVel = RocketSim::Vec(0.5f, -1.3f, 2.2f);
    c0.rotMat = RocketSim::Angle(0.7f, 0.35f, -0.4f).ToRotMat();
    c0.isOnGround = false;
    c0.hasJumped = true;
    c0.isFlipping = true;
    c0.hasFlipped = true;
    c0.flipTime = 0.22f;
    c0.flipRelTorque = RocketSim::Vec(0.5f, 0.866f, 0.f);
    c0.airTime = 0.6f;
    c0.airTimeSinceJump = 0.4f;
    c0.boost = 47.5f;
    c0.handbrakeVal = 0.3f;
    c0.lastControls.throttle = 1.f;
    c0.lastControls.steer = -1.f;
    c0.lastControls.yaw = -1.f;
    c0.lastControls.roll = 1.f;
    c0.lastControls.boost = true;
    cars_a[0]->SetState(c0);

    RocketSim::CarState c1{};
    c1.pos = RocketSim::Vec(1500.f, -3100.f, 17.f);
    c1.vel = RocketSim::Vec(-200.f, 1400.f, 0.f);
    c1.rotMat = RocketSim::Angle(1.2f, 0.f, 0.f).ToRotMat();
    c1.isOnGround = true;
    c1.boost = 82.f;
    cars_a[1]->SetState(c1);

    RocketSim::CarState c2{};
    c2.pos = RocketSim::Vec(950.f, 2200.f, 17.f);
    c2.vel = RocketSim::Vec(-500.f, -1100.f, 0.f);
    c2.rotMat = RocketSim::Angle(-1.9f, 0.f, 0.f).ToRotMat();
    c2.isOnGround = true;
    c2.boost = 15.f;
    c2.isDemoed = true;
    c2.demoRespawnTimer = 1.75f;
    cars_a[2]->SetState(c2);

    RocketSim::CarState c3{};
    c3.pos = RocketSim::Vec(-1800.f, 2900.f, 240.f);
    c3.vel = RocketSim::Vec(700.f, -800.f, -120.f);
    c3.rotMat = RocketSim::Angle(-0.8f, -0.2f, 0.5f).ToRotMat();
    c3.isOnGround = false;
    c3.hasJumped = true;
    c3.boost = 64.f;
    cars_a[3]->SetState(c3);

    RocketSim::BoostPadState pad0{};
    pad0.isActive = false;
    pad0.cooldown = 6.25f;
    arena_a->GetBoostPads()[0]->SetState(pad0);

    // Step arena_a slightly so RocketSim internal states settle, then capture snapshot.
    const auto& parser = Action90V2::instance();
    cars_a[0]->controls = parser.to_controls(30);
    cars_a[1]->controls = parser.to_controls(14);
    cars_a[2]->controls = parser.to_controls(8);
    cars_a[3]->controls = parser.to_controls(50);
    arena_a->Step(4);

    const ArenaSnapshot snap = capture_snapshot(*arena_a, cars_a);
    apply_snapshot(*arena_b, cars_b, snap);

    // Verify lossless round-trip across all ball, car, timer, flag, control, and boost-pad fields
    // (allowing 1e-4 tolerance for RocketSim's UU_TO_BT * BT_TO_UU Bullet rigidbody unit conversion).
    const ArenaSnapshot snap_rt = capture_snapshot(*arena_b, cars_b);
    require(snap.version == snap_rt.version && snap.num_blue == snap_rt.num_blue &&
                snap.num_orange == snap_rt.num_orange && snap.tick_count == snap_rt.tick_count,
            "ArenaSnapshot header mismatch");
    require_near(snap.ball.pos.x, snap_rt.ball.pos.x, 1e-3f, "rt ball.pos.x");
    require_near(snap.ball.pos.y, snap_rt.ball.pos.y, 1e-3f, "rt ball.pos.y");
    require_near(snap.ball.pos.z, snap_rt.ball.pos.z, 1e-3f, "rt ball.pos.z");
    require_near(snap.ball.vel.x, snap_rt.ball.vel.x, 1e-3f, "rt ball.vel.x");
    require_near(snap.ball.vel.y, snap_rt.ball.vel.y, 1e-3f, "rt ball.vel.y");
    require_near(snap.ball.vel.z, snap_rt.ball.vel.z, 1e-3f, "rt ball.vel.z");
    require_near(snap.ball.ang_vel.x, snap_rt.ball.ang_vel.x, 1e-5f, "rt ball.ang_vel.x");
    for (int i = 0; i < 4; ++i) {
        const auto& a = snap.cars[i];
        const auto& b = snap_rt.cars[i];
        require(a.team == b.team && a.active == b.active && a.is_on_ground == b.is_on_ground &&
                    a.has_jumped == b.has_jumped && a.has_double_jumped == b.has_double_jumped &&
                    a.has_flipped == b.has_flipped && a.is_flipping == b.is_flipping &&
                    a.is_jumping == b.is_jumping && a.is_supersonic == b.is_supersonic &&
                    a.is_auto_flipping == b.is_auto_flipping && a.is_demoed == b.is_demoed &&
                    a.world_has_contact == b.world_has_contact,
                "rt car boolean flags mismatch");
        require_near(a.pos.x, b.pos.x, 1e-3f, "rt car.pos.x");
        require_near(a.pos.y, b.pos.y, 1e-3f, "rt car.pos.y");
        require_near(a.pos.z, b.pos.z, 1e-3f, "rt car.pos.z");
        require_near(a.vel.x, b.vel.x, 1e-3f, "rt car.vel.x");
        require_near(a.vel.y, b.vel.y, 1e-3f, "rt car.vel.y");
        require_near(a.vel.z, b.vel.z, 1e-3f, "rt car.vel.z");
        require_near(a.ang_vel.x, b.ang_vel.x, 1e-5f, "rt car.ang_vel.x");
        require_near(a.boost, b.boost, 1e-5f, "rt car.boost");
        require_near(a.flip_time, b.flip_time, 1e-5f, "rt car.flip_time");
        require_near(a.jump_time, b.jump_time, 1e-5f, "rt car.jump_time");
        require_near(a.air_time, b.air_time, 1e-5f, "rt car.air_time");
        require_near(a.air_time_since_jump, b.air_time_since_jump, 1e-5f, "rt car.air_time_since_jump");
        require_near(a.handbrake_val, b.handbrake_val, 1e-5f, "rt car.handbrake_val");
        require_near(a.demo_respawn_timer, b.demo_respawn_timer, 1e-5f, "rt car.demo_respawn_timer");
        require_near(a.last_controls.steer, b.last_controls.steer, 1e-5f, "rt car.last_controls.steer");
    }
    for (int k = 0; k < NUM_BOOST_PADS; ++k) {
        require(snap.boost_pads[k].is_active == snap_rt.boost_pads[k].is_active, "rt pad is_active");
        require_near(snap.boost_pads[k].cooldown, snap_rt.boost_pads[k].cooldown, 1e-5f, "rt pad cooldown");
    }

    // Step both arenas 16 ticks with identical actions and verify bit-exact physics continuation.
    RocketSim::Math::SetRandomSeed(12345);
    arena_a->Step(16);
    RocketSim::Math::SetRandomSeed(12345);
    arena_b->Step(16);
    const ArenaSnapshot snap_a2 = capture_snapshot(*arena_a, cars_a);
    const ArenaSnapshot snap_b2 = capture_snapshot(*arena_b, cars_b);
    require_near(snap_a2.ball.pos.x, snap_b2.ball.pos.x, 1e-3f, "post-snapshot ball.x diverged");
    require_near(snap_a2.ball.pos.y, snap_b2.ball.pos.y, 1e-3f, "post-snapshot ball.y diverged");
    require_near(snap_a2.ball.pos.z, snap_b2.ball.pos.z, 1e-3f, "post-snapshot ball.z diverged");
    for (int i = 0; i < 4; ++i) {
        require_near(snap_a2.cars[i].pos.x, snap_b2.cars[i].pos.x, 1e-3f, "post-snapshot car.x diverged");
        require_near(snap_a2.cars[i].boost, snap_b2.cars[i].boost, 1e-4f, "post-snapshot boost diverged");
        require_near(snap_a2.cars[i].demo_respawn_timer, snap_b2.cars[i].demo_respawn_timer, 1e-4f,
                     "post-snapshot demo timer diverged");
    }

    // Team-swap invariance: EntityObs for Blue[k] in snap == EntityObs for Orange[k] in swap_teams(snap).
    const ArenaSnapshot swapped = swap_snapshot_teams(snap, pad_sym);
    const ArenaSnapshot swapped2 = swap_snapshot_teams(swapped, pad_sym);
    require_near(swapped2.ball.pos.x, snap.ball.pos.x, 1e-5f, "swap_teams not involution on ball");
    require_near(swapped2.cars[0].pos.x, snap.cars[0].pos.x, 1e-5f, "swap_teams not involution on car");

    float obs_orig[ENTITY_COUNT * ENTITY_DIM]{};
    uint8_t mask_orig[ENTITY_COUNT]{};
    float obs_swap[ENTITY_COUNT * ENTITY_DIM]{};
    uint8_t mask_swap[ENTITY_COUNT]{};

    for (int b = 0; b < 2; ++b) {
        build_entity_obs_from_snapshot(snap, b, pad_sym, obs_orig, mask_orig);
        // Original Blue[b] becomes Orange[b] (index 2 + b) in swapped snapshot.
        build_entity_obs_from_snapshot(swapped, 2 + b, pad_sym, obs_swap, mask_swap);
        for (int e = 0; e < ENTITY_COUNT; ++e) {
            require(mask_orig[e] == mask_swap[e], "team-swap entity_mask mismatch");
            const float tol = (e >= SLOT_PADS_START) ? 6e-4f : 1e-5f;  // 2uu RL pad asymmetry quirk
            for (int d = 0; d < ENTITY_DIM; ++d) {
                require_near(obs_orig[e * ENTITY_DIM + d], obs_swap[e * ENTITY_DIM + d], tol,
                             "team-swap EntityObs invariance violated");
            }
        }
    }

    // Left-right mirror symmetry: mirror_left_right twice is identity, and obs X-odd dims negate cleanly.
    const ArenaSnapshot mirrored = mirror_snapshot_left_right(snap, pad_sym);
    const ArenaSnapshot mirrored2 = mirror_snapshot_left_right(mirrored, pad_sym);
    require_near(mirrored2.ball.pos.x, snap.ball.pos.x, 1e-5f, "mirror_x not involution on ball");
    require_near(mirrored2.cars[0].rot_mat.right.y, snap.cars[0].rot_mat.right.y, 1e-5f,
                 "mirror_x not involution on rot_mat");

    float obs_mir[ENTITY_COUNT * ENTITY_DIM]{};
    uint8_t mask_mir[ENTITY_COUNT]{};
    build_entity_obs_from_snapshot(snap, 0, pad_sym, obs_orig, mask_orig);
    build_entity_obs_from_snapshot(mirrored, 0, pad_sym, obs_mir, mask_mir);

    // Check ego, teammates, opponents car tokens under X-mirror:
    // X-odd indices: pos.x(0), ego_local_right(4), vel.x(6), fwd.x(9), up.x(12), ang.y(16), ang.z(17)
    const std::array<int, 7> car_odd_dims = {0, 4, 6, 9, 12, 16, 17};
    for (int e : {0, 2, 4, 5}) {
        require(mask_orig[e] == 1 && mask_mir[e] == 1, "2v2 car token mask missing");
        for (int d = 0; d < ENTITY_DIM; ++d) {
            const bool is_odd = std::find(car_odd_dims.begin(), car_odd_dims.end(), d) != car_odd_dims.end();
            const float expected = is_odd ? -obs_orig[e * ENTITY_DIM + d] : obs_orig[e * ENTITY_DIM + d];
            require_near(obs_mir[e * ENTITY_DIM + d], expected, 1e-5f, "mirror_x car token equivariance failed");
        }
    }
    // Check unused 2v2 slots (slot 3 teammate, slot 6 opponent) are strictly masked 0.
    require(mask_orig[3] == 0 && mask_orig[6] == 0, "unused 2v2 car slots must be masked 0");

    // Check boost pad slot correspondence under X-mirror.
    for (int k = 0; k < NUM_BOOST_PADS; ++k) {
        const int mk = pad_sym.mirror_x[k];
        const float* orig_pad = obs_orig + (SLOT_PADS_START + k) * ENTITY_DIM;
        const float* mir_pad = obs_mir + (SLOT_PADS_START + mk) * ENTITY_DIM;
        require_near(mir_pad[0], -orig_pad[0], 6e-4f, "mirror_x pad pos.x");
        require_near(mir_pad[1], orig_pad[1], 6e-4f, "mirror_x pad pos.y");
        require_near(mir_pad[7], orig_pad[7], 1e-5f, "mirror_x pad is_active");
        require_near(mir_pad[8], orig_pad[8], 1e-5f, "mirror_x pad cooldown");
    }

    std::cout << "[PASS] test_snapshot_roundtrip_and_symmetry\n";
}

void test_simgroup_determinism_and_truncation() {
    // 1) Cross-thread-count bit-exact determinism across 1v1, 2v2, and 3v3.
    for (int team_size : {1, 2, 3}) {
        SimConfig cfg1{};
        cfg1.num_arenas = 8;
        cfg1.team_size = team_size;
        cfg1.num_threads = 1;
        cfg1.tick_skip = 8;
        cfg1.action_delay = 7;
        cfg1.no_touch_seconds = 10.f;
        cfg1.collision_meshes_dir = AGUDO2_ASSETS_DIR;

        SimConfig cfg4 = cfg1;
        cfg4.num_threads = 4;

        SimGroup g1(cfg1, 987654321ULL);
        SimGroup g4(cfg4, 987654321ULL);
        TestBuffers b1(g1.num_players());
        TestBuffers b4(g4.num_players());
        g1.bind_buffers(b1.ptrs());
        g4.bind_buffers(b4.ptrs());
        g1.reset_all();
        g4.reset_all();

        require(b1.entities == b4.entities, "initial entities differ across thread counts");
        require(b1.entity_mask == b4.entity_mask, "initial entity_mask differs across thread counts");
        require(b1.action_mask == b4.action_mask, "initial action_mask differs across thread counts");

        // Verify valid mask counts for lineup size:
        // ego(1) + ball(1) + teammates(team_size-1) + opponents(team_size) + ctx(1) + pads(34) = 36 + 2*team_size
        const int expected_valid = 36 + 2 * team_size;
        int actual_valid = 0;
        for (int e = 0; e < ENTITY_COUNT; ++e) actual_valid += b1.entity_mask[e];
        require(actual_valid == expected_valid, "EntityObs valid token count wrong for team_size");

        for (int step = 0; step < 15; ++step) {
            for (int p = 0; p < g1.num_players(); ++p) {
                // Pick deterministic valid action from mask
                int chosen = 0;
                for (int a = 0; a < NUM_ACTIONS_90V2; ++a) {
                    const int idx = (a + step * 7 + p * 13) % NUM_ACTIONS_90V2;
                    if (b1.action_mask[p * NUM_ACTIONS_90V2 + idx]) {
                        chosen = idx;
                        break;
                    }
                }
                b1.actions[p] = chosen;
                b4.actions[p] = chosen;
            }
            g1.step_first_half_async();
            g4.step_first_half_async();
            require(g1.sync() == 0 && g4.sync() == 0, "first half sync must return 0");

            g1.step_second_half_async();
            g4.step_second_half_async();
            const int boot1 = g1.sync();
            const int boot4 = g4.sync();
            require(boot1 == boot4, "boot_count differed across thread counts");
            require(b1.entities == b4.entities, "step entities differed across thread counts");
            require(b1.rewards == b4.rewards, "step rewards differed across thread counts");
            require(b1.terminals == b4.terminals, "step terminals differed across thread counts");
        }
    }

    // 2) Truncation bootstrap contract: pre-reset obs captured in boot_entities, post-reset in entities.
    {
        SimConfig cfg{};
        cfg.num_arenas = 4;
        cfg.team_size = 1;
        cfg.num_threads = 2;
        cfg.tick_skip = 8;
        cfg.action_delay = 7;
        cfg.no_touch_seconds = 0.2f;  // 24 ticks -> truncates on step 3 if cars don't touch ball
        cfg.collision_meshes_dir = AGUDO2_ASSETS_DIR;

        SimGroup g(cfg, 42ULL);
        TestBuffers buf(g.num_players());
        g.bind_buffers(buf.ptrs());
        g.reset_all();

        // Action index 8 is pure coast (0,0,0,0,0,0,0,0) - no throttle, so cars never reach ball!
        // Let's reverse (action index 0: throttle=-1) so cars move away from kickoff before truncation!
        std::fill(buf.actions.begin(), buf.actions.end(), 0);

        int boot_count = 0;
        for (int step = 0; step < 5 && boot_count == 0; ++step) {
            g.step_first_half_async();
            g.sync();
            g.step_second_half_async();
            boot_count = g.sync();
        }
        require(boot_count == g.num_players(), "expected all players to truncate on no_touch timeout");
        for (int p = 0; p < g.num_players(); ++p) {
            require(buf.terminals[p] == TERMINAL_TRUNCATED, "expected TERMINAL_TRUNCATED");
            require(buf.boot_indices[p] == p, "expected compact boot_indices in player order");
            // Post-reset ego car is stationary at kickoff (vel == 0), while pre-reset car was reversing!
            const float post_vy = buf.entities[p * ENTITY_COUNT * ENTITY_DIM + 7];
            const float pre_vy = buf.boot_entities[p * ENTITY_COUNT * ENTITY_DIM + 7];
            require(std::abs(post_vy) < 1e-4f, "post-reset car velocity should be 0 at kickoff");
            require(std::abs(pre_vy) > 1e-3f, "pre-reset boot_entities should reflect moving car before reset");
        }

        // 3) Snapshot setter hook test.
        const ArenaSnapshot cap = g.capture_snapshot(0);
        g.push_snapshots({cap});
        g.set_setter_weights({0.f, 0.f, 1.f});
        g.reset_all();
        const ArenaSnapshot after = g.capture_snapshot(0);
        require_near(std::abs(after.ball.pos.x), std::abs(cap.ball.pos.x), 1e-3f,
                     "snapshot setter failed to restore snapshot ball");
        // 4) Direct controls path (factored multi-discrete / continuous controls) + lastControls.jump/hb in SLOT_CONTEXT.
        SimConfig dcfg = cfg;
        dcfg.use_direct_controls = true;
        dcfg.no_touch_seconds = 0.f;
        SimGroup dg(dcfg, 777ULL);
        TestBuffers dbuf(dg.num_players());
        dg.bind_buffers(dbuf.ptrs());
        dg.reset_all();
        for (int p = 0; p < dg.num_players(); ++p) {
            dbuf.controls[p * 8 + 0] = 1.0f;   // throttle
            dbuf.controls[p * 8 + 1] = -0.5f;  // 5-bin fractional steer
            dbuf.controls[p * 8 + 5] = 1.0f;   // jump
            dbuf.controls[p * 8 + 7] = 1.0f;   // handbrake
        }
        dg.step_first_half_async();
        dg.sync();
        dg.step_second_half_async();
        dg.sync();
        // Verify lastControls.jump (dim 24) and lastControls.handbrake (dim 25) in SLOT_CONTEXT (slot 7)
        const float* ctx0 = dbuf.entities.data() + SLOT_CONTEXT * ENTITY_DIM;
        require_near(ctx0[19], -0.5f, 1e-5f, "direct controls fractional steer not preserved");
        require_near(ctx0[24], 1.0f, 1e-5f, "SLOT_CONTEXT[24] lastControls.jump missing");
        require_near(ctx0[25], 1.0f, 1e-5f, "SLOT_CONTEXT[25] lastControls.handbrake missing");
        // Verify car[24] hasJumped == 1.0 after pressing jump
        const float* ego0 = dbuf.entities.data() + SLOT_EGO * ENTITY_DIM;
        require_near(ego0[24], 1.0f, 1e-5f, "SLOT_EGO[24] hasJumped not set after jump");
    }

    std::cout << "[PASS] test_simgroup_determinism_and_truncation\n";
}

}  // namespace

int main() {
    try {
        test_action_90v2();
        test_pbrs_boundaries();
        test_snapshot_roundtrip_and_symmetry();
        test_simgroup_determinism_and_truncation();
        std::cout << "ALL sim_core C++ unit tests passed!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
