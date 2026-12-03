#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <RocketSim.h>

#include "action_90v2.hpp"
#include "obs_entity.hpp"
#include "rewards.hpp"
#include "setters.hpp"
#include "snapshot.hpp"

namespace agudo {

// Thread-safe one-time RocketSim mesh initialization.
// Accepts either the parent directory containing `soccar/` (e.g. `assets`) or `assets/soccar` directly.
void init_rocketsim(const std::string& collision_meshes_dir, bool silent = true);

struct SimConfig {
    int num_arenas = 256;
    int team_size = 1;            // 1 = 1v1, 2 = 2v2, 3 = 3v3
    int num_threads = 0;          // 0 = auto (hardware_concurrency / 2, clamped to [1, num_arenas])
    int tick_skip = 8;
    int action_delay = 7;         // 0 <= action_delay <= tick_skip
    float no_touch_seconds = 10.f;
    float max_episode_seconds = 120.f;
    RewardConfig reward{};
    std::string collision_meshes_dir = "assets";
    bool pin_threads = false;
    int thread_affinity_offset = 0;
    bool light_mem_weight = true;   // Use RocketSim ArenaMemWeightMode::LIGHT for speed & cache footprint
    bool use_direct_controls = false; // If true, read float[P_g, 8] from buffers_.controls instead of Action90V2
};

// Raw pointers to pinned CPU tensors allocated once by Python.
// Shapes (P_g = num_arenas * 2 * team_size):
//   entities         : [P_g, 42, 26] float32
//   entity_mask      : [P_g, 42]     uint8
//   action_mask      : [P_g, 90]     uint8
//   actions          : [P_g]         int32    (used when use_direct_controls == false)
//   controls         : [P_g, 8]      float32  (optional; used when use_direct_controls == true)
//   rewards          : [P_g, 2]      float32
//   terminals        : [P_g]         int8
//   boot_indices     : [P_g]         int32
//   boot_entities    : [P_g, 42, 26] float32
//   boot_entity_mask : [P_g, 42]     uint8
struct GroupBufferPointers {
    float* entities = nullptr;
    uint8_t* entity_mask = nullptr;
    uint8_t* action_mask = nullptr;
    const int32_t* actions = nullptr;
    const float* controls = nullptr;
    float* rewards = nullptr;
    int8_t* terminals = nullptr;
    int32_t* boot_indices = nullptr;
    float* boot_entities = nullptr;
    uint8_t* boot_entity_mask = nullptr;

    bool is_complete() const {
        return entities && entity_mask && action_mask && (actions || controls) &&
               rewards && terminals && boot_indices && boot_entities && boot_entity_mask;
    }
};

class SimGroup {
public:
    SimGroup(const SimConfig& config, uint64_t base_seed);
    ~SimGroup();

    SimGroup(const SimGroup&) = delete;
    SimGroup& operator=(const SimGroup&) = delete;

    void bind_buffers(const GroupBufferPointers& ptrs);

    // Synchronous reset of all arenas + initial obs/action_mask write.
    void reset_all();

    // Asynchronous two-half step (callers release GIL in Python bindings).
    void step_first_half_async();
    void step_second_half_async();

    // Waits for active async job. Returns compacted truncated bootstrap player count
    // (non-zero only after step_second_half_async).
    int sync();

    // Phase 2/3 curriculum hooks (zero runtime overhead when unused).
    void set_setter_weights(const std::vector<float>& weights);
    void push_snapshots(std::vector<ArenaSnapshot> snapshots);
    ArenaSnapshot capture_snapshot(int arena_idx) const;
    const BoostPadSymmetry& pad_symmetry() const { return *pad_sym_; }

    int num_arenas() const { return config_.num_arenas; }
    int team_size() const { return config_.team_size; }
    int players_per_arena() const { return players_per_arena_; }
    int num_players() const { return num_players_; }
    int num_threads() const { return num_threads_; }

private:
    enum class JobKind : int {
        NONE = 0,
        CREATE = 1,
        RESET_ALL = 2,
        FIRST_HALF = 3,
        SECOND_HALF = 4,
    };

    struct ArenaSlot {
        std::unique_ptr<RocketSim::Arena> arena;
        std::vector<RocketSim::Car*> ordered_cars;  // [0..team_size-1] BLUE, [team_size..2*team_size-1] ORANGE
        RocketSim::Team car_teams[MAX_CARS]{};
        std::mt19937_64 rng;
        uint64_t arena_seed = 0;
        uint64_t step_counter = 0;
        uint64_t step_start_tick = 0;
        int no_touch_ticks = 0;
        int episode_ticks = 0;
        ArenaRewardState reward_state{};
    };

    struct WorkerBootScratch {
        std::vector<int32_t> indices;
        std::vector<float> entities;
        std::vector<uint8_t> entity_mask;
        int count = 0;

        void reserve_players(int max_players) {
            indices.resize(static_cast<std::size_t>(max_players));
            entities.resize(static_cast<std::size_t>(max_players) * ENTITY_COUNT * ENTITY_DIM);
            entity_mask.resize(static_cast<std::size_t>(max_players) * ENTITY_COUNT);
            count = 0;
        }
    };

    struct alignas(64) WorkerState {
        int worker_id = 0;
        int start_arena = 0;
        int end_arena = 0;
        WorkerBootScratch boot;
    };

    void worker_loop(int worker_id);
    void dispatch_job(JobKind kind);
    void wait_job();

    void run_create_chunk(int start_a, int end_a);
    void run_reset_chunk(int start_a, int end_a);
    void run_first_half_chunk(int start_a, int end_a);
    void run_second_half_chunk(int worker_id, int start_a, int end_a);

    void reset_single_arena(int arena_idx);
    void write_obs_and_masks(
        int arena_idx,
        const RocketSim::CarState* car_states,
        const RocketSim::BallState& ball_state,
        const RocketSim::BoostPadState* pad_states);

    SimConfig config_;
    uint64_t base_seed_ = 0;
    int players_per_arena_ = 2;
    int num_players_ = 0;
    int num_threads_ = 1;
    int max_no_touch_ticks_ = 0;
    int max_episode_ticks_ = 0;

    GroupBufferPointers buffers_{};
    SetterPool setter_pool_;
    const BoostPadSymmetry* pad_sym_ = nullptr;

    std::vector<ArenaSlot> arenas_;
    std::vector<WorkerState> workers_;
    std::vector<std::thread> threads_;

    // Persistent worker pool synchronization
    std::mutex work_mutex_;
    std::condition_variable work_cv_;
    std::mutex done_mutex_;
    std::condition_variable done_cv_;
    uint64_t job_epoch_ = 0;
    JobKind current_job_ = JobKind::NONE;
    JobKind last_dispatched_job_ = JobKind::NONE;
    std::atomic<int> remaining_workers_{0};
    bool stop_workers_ = false;
    bool job_in_flight_ = false;
    std::exception_ptr worker_exception_;
    std::mutex exc_mutex_;
};

}  // namespace agudo
