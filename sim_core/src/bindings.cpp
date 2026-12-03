#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "action_90v2.hpp"
#include "arena_group.hpp"
#include "obs_entity.hpp"
#include "rewards.hpp"
#include "snapshot.hpp"

namespace nb = nanobind;
using namespace agudo;

namespace {

template <typename T>
T* ptr_from_addr(uintptr_t addr) {
    return reinterpret_cast<T*>(addr);
}

nb::bytes snapshot_to_bytes(const ArenaSnapshot& snap) {
    return nb::bytes(reinterpret_cast<const char*>(&snap), sizeof(ArenaSnapshot));
}

ArenaSnapshot snapshot_from_bytes(const nb::bytes& b) {
    if (b.size() != sizeof(ArenaSnapshot)) {
        throw std::invalid_argument("ArenaSnapshot byte size mismatch");
    }
    ArenaSnapshot snap{};
    std::memcpy(&snap, b.c_str(), sizeof(ArenaSnapshot));
    return snap;
}

nb::dict arena_state_dict(const SimGroup& grp, int arena_idx) {
    const ArenaSnapshot snap = grp.capture_snapshot(arena_idx);
    const BoostPadSymmetry& sym = grp.pad_symmetry();

    auto vec3_tuple = [](const Vec3Pod& v) {
        return nb::make_tuple(v.x, v.y, v.z);
    };

    nb::dict ball;
    ball["pos"] = vec3_tuple(snap.ball.pos);
    ball["vel"] = vec3_tuple(snap.ball.vel);
    ball["ang_vel"] = vec3_tuple(snap.ball.ang_vel);

    nb::list cars;
    const int n_cars = static_cast<int>(snap.num_blue) + snap.num_orange;
    for (int i = 0; i < n_cars; ++i) {
        const CarSnapshot& c = snap.cars[i];
        nb::dict cd;
        cd["team"] = static_cast<int>(c.team);
        cd["pos"] = vec3_tuple(c.pos);
        cd["vel"] = vec3_tuple(c.vel);
        cd["ang_vel"] = vec3_tuple(c.ang_vel);
        cd["forward"] = vec3_tuple(c.rot_mat.forward);
        cd["right"] = vec3_tuple(c.rot_mat.right);
        cd["up"] = vec3_tuple(c.rot_mat.up);
        cd["boost"] = c.boost;
        cd["is_on_ground"] = c.is_on_ground != 0;
        cd["has_jumped"] = c.has_jumped != 0;
        cd["has_double_jumped"] = c.has_double_jumped != 0;
        cd["has_flipped"] = c.has_flipped != 0;
        cd["is_demoed"] = c.is_demoed != 0;
        cd["demo_respawn_timer"] = c.demo_respawn_timer;
        cd["air_time_since_jump"] = c.air_time_since_jump;
        // RocketSim HasFlipOrJump exact condition:
        // on_ground || !has_jumped || (!has_double_jumped && !has_flipped && air_time_since_jump < 1.25f)
        const bool has_flip_or_jump =
            (c.is_on_ground != 0) || (c.has_jumped == 0) ||
            ((c.has_double_jumped == 0) && (c.has_flipped == 0) &&
             c.air_time_since_jump < RocketSim::RLConst::DOUBLEJUMP_MAX_DELAY);
        cd["has_flip_or_jump"] = has_flip_or_jump;
        cd["last_controls"] = nb::make_tuple(
            c.last_controls.throttle,
            c.last_controls.steer,
            c.last_controls.pitch,
            c.last_controls.yaw,
            c.last_controls.roll,
            static_cast<float>(c.last_controls.jump),
            static_cast<float>(c.last_controls.boost),
            static_cast<float>(c.last_controls.handbrake));
        cars.append(cd);
    }

    nb::list pads;
    for (int k = 0; k < NUM_BOOST_PADS; ++k) {
        nb::dict pd;
        pd["pos"] = vec3_tuple(sym.positions[k]);
        pd["is_big"] = sym.is_big[k] != 0;
        pd["is_active"] = snap.boost_pads[k].is_active != 0;
        pd["cooldown"] = snap.boost_pads[k].cooldown;
        pads.append(pd);
    }

    nb::dict out;
    out["tick_count"] = snap.tick_count;
    out["ball"] = ball;
    out["cars"] = cars;
    out["boost_pads"] = pads;
    return out;
}

}  // namespace

NB_MODULE(_sim_core, m) {
    m.doc() = "Thin C++20 RocketSim simulation core for agudo2 (zero Torch/CUDA linkage)";

    m.attr("ENTITY_COUNT") = ENTITY_COUNT;
    m.attr("ENTITY_DIM") = ENTITY_DIM;
    m.attr("NUM_ACTIONS") = NUM_ACTIONS_90V2;
    m.attr("MAX_CARS") = MAX_CARS;
    m.attr("NUM_BOOST_PADS") = NUM_BOOST_PADS;
    m.attr("TERMINAL_NOT_TERMINAL") = static_cast<int>(TERMINAL_NOT_TERMINAL);
    m.attr("TERMINAL_NORMAL") = static_cast<int>(TERMINAL_NORMAL);
    m.attr("TERMINAL_TRUNCATED") = static_cast<int>(TERMINAL_TRUNCATED);
    m.attr("SNAPSHOT_BYTES") = sizeof(ArenaSnapshot);

    m.def("init_rocketsim", &init_rocketsim,
          nb::arg("collision_meshes_dir"),
          nb::arg("silent") = true,
          nb::call_guard<nb::gil_scoped_release>());

    nb::class_<RewardConfig>(m, "RewardConfig")
        .def(nb::init<>())
        .def_rw("goal_weight", &RewardConfig::goal_weight)
        .def_rw("first_touch_weight", &RewardConfig::first_touch_weight)
        .def_rw("target_distance_weight", &RewardConfig::target_distance_weight)
        .def_rw("ball_progress_weight", &RewardConfig::ball_progress_weight)
        .def_rw("normalization_distance", &RewardConfig::normalization_distance)
        .def_rw("potential_gamma", &RewardConfig::potential_gamma);

    nb::class_<SimConfig>(m, "SimConfig")
        .def(nb::init<>())
        .def_rw("num_arenas", &SimConfig::num_arenas)
        .def_rw("team_size", &SimConfig::team_size)
        .def_rw("num_threads", &SimConfig::num_threads)
        .def_rw("tick_skip", &SimConfig::tick_skip)
        .def_rw("action_delay", &SimConfig::action_delay)
        .def_rw("no_touch_seconds", &SimConfig::no_touch_seconds)
        .def_rw("max_episode_seconds", &SimConfig::max_episode_seconds)
        .def_rw("reward", &SimConfig::reward)
        .def_rw("collision_meshes_dir", &SimConfig::collision_meshes_dir)
        .def_rw("pin_threads", &SimConfig::pin_threads)
        .def_rw("thread_affinity_offset", &SimConfig::thread_affinity_offset)
        .def_rw("light_mem_weight", &SimConfig::light_mem_weight);

    nb::class_<GroupBufferPointers>(m, "GroupBufferPointers")
        .def(nb::init<>())
        .def("set_ptrs", [](GroupBufferPointers& self,
                            uintptr_t entities,
                            uintptr_t entity_mask,
                            uintptr_t action_mask,
                            uintptr_t actions,
                            uintptr_t rewards,
                            uintptr_t terminals,
                            uintptr_t boot_indices,
                            uintptr_t boot_entities,
                            uintptr_t boot_entity_mask) {
            self.entities = ptr_from_addr<float>(entities);
            self.entity_mask = ptr_from_addr<uint8_t>(entity_mask);
            self.action_mask = ptr_from_addr<uint8_t>(action_mask);
            self.actions = ptr_from_addr<const int32_t>(actions);
            self.rewards = ptr_from_addr<float>(rewards);
            self.terminals = ptr_from_addr<int8_t>(terminals);
            self.boot_indices = ptr_from_addr<int32_t>(boot_indices);
            self.boot_entities = ptr_from_addr<float>(boot_entities);
            self.boot_entity_mask = ptr_from_addr<uint8_t>(boot_entity_mask);
        },
             nb::arg("entities"),
             nb::arg("entity_mask"),
             nb::arg("action_mask"),
             nb::arg("actions"),
             nb::arg("rewards"),
             nb::arg("terminals"),
             nb::arg("boot_indices"),
             nb::arg("boot_entities"),
             nb::arg("boot_entity_mask"));

    nb::class_<ArenaSnapshot>(m, "ArenaSnapshot")
        .def(nb::init<>())
        .def_ro("version", &ArenaSnapshot::version)
        .def_ro("num_blue", &ArenaSnapshot::num_blue)
        .def_ro("num_orange", &ArenaSnapshot::num_orange)
        .def_ro("tick_count", &ArenaSnapshot::tick_count)
        .def("to_bytes", &snapshot_to_bytes)
        .def_static("from_bytes", &snapshot_from_bytes);

    nb::class_<SimGroup>(m, "SimGroup")
        .def(nb::init<const SimConfig&, uint64_t>(),
             nb::arg("config"),
             nb::arg("base_seed") = 1ULL,
             nb::call_guard<nb::gil_scoped_release>())
        .def("bind_buffers", &SimGroup::bind_buffers, nb::arg("ptrs"))
        .def("reset_all", &SimGroup::reset_all, nb::call_guard<nb::gil_scoped_release>())
        .def("step_first_half_async", &SimGroup::step_first_half_async, nb::call_guard<nb::gil_scoped_release>())
        .def("step_second_half_async", &SimGroup::step_second_half_async, nb::call_guard<nb::gil_scoped_release>())
        .def("sync", &SimGroup::sync, nb::call_guard<nb::gil_scoped_release>())
        .def("set_setter_weights", &SimGroup::set_setter_weights, nb::arg("weights"))
        .def("push_snapshots", &SimGroup::push_snapshots, nb::arg("snapshots"))
        .def("capture_snapshot", &SimGroup::capture_snapshot, nb::arg("arena_idx"))
        .def("get_arena_state", &arena_state_dict, nb::arg("arena_idx"))
        .def_prop_ro("num_arenas", &SimGroup::num_arenas)
        .def_prop_ro("team_size", &SimGroup::team_size)
        .def_prop_ro("players_per_arena", &SimGroup::players_per_arena)
        .def_prop_ro("num_players", &SimGroup::num_players)
        .def_prop_ro("num_threads", &SimGroup::num_threads);
}
