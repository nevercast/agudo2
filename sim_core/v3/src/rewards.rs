use rocketsim::{BallState, CarState, Team, Vec3A};

use crate::snapshot::MAX_CARS;

pub const TERMINAL_NOT_TERMINAL: i8 = 0;
pub const TERMINAL_NORMAL: i8 = 1;
pub const TERMINAL_TRUNCATED: i8 = 2;

const BACK_WALL_Y: f32 = 5120.0;
const INV_CAR_MAX_SPEED: f32 = 1.0 / 2300.0;
const INV_BALL_MAX_SPEED: f32 = 1.0 / 6000.0;

#[derive(Clone, Copy, Debug)]
pub struct RewardConfig {
    pub goal_weight: f32,
    pub first_touch_weight: f32,
    pub touch_weight: f32,
    pub target_distance_weight: f32,
    pub ball_progress_weight: f32,
    pub vel_to_ball_weight: f32,
    pub vel_ball_to_goal_weight: f32,
    pub face_ball_weight: f32,
    pub touch_accel_weight: f32,
    pub aerial_touch_weight: f32,
    pub boost_pickup_weight: f32,
    pub normalization_distance: f32,
    pub potential_gamma: f32,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            goal_weight: 1.0,
            first_touch_weight: 0.25,
            touch_weight: 0.0,
            target_distance_weight: 0.05,
            ball_progress_weight: 0.10,
            vel_to_ball_weight: 0.0,
            vel_ball_to_goal_weight: 0.0,
            face_ball_weight: 0.0,
            touch_accel_weight: 0.0,
            aerial_touch_weight: 0.0,
            boost_pickup_weight: 0.0,
            normalization_distance: 12000.0,
            potential_gamma: 0.99,
        }
    }
}

#[inline]
fn scoring_team_from_ball(ball_pos: Vec3A) -> Team {
    if ball_pos.y > 0.0 {
        Team::Blue
    } else {
        Team::Orange
    }
}

#[inline]
pub fn target_distance_potential(car_pos: Vec3A, ball_pos: Vec3A, normalization_distance: f32) -> f32 {
    let ratio = car_pos.distance(ball_pos) / normalization_distance;
    1.0 - ratio.clamp(0.0, 1.0)
}

#[inline]
pub fn ball_progress_potential(team: Team, ball_pos: Vec3A) -> f32 {
    let blue_progress = ((ball_pos.y + BACK_WALL_Y) / (2.0 * BACK_WALL_Y)).clamp(0.0, 1.0);
    if team == Team::Blue {
        blue_progress
    } else {
        1.0 - blue_progress
    }
}

#[derive(Clone, Debug, Default)]
pub struct ArenaRewardState {
    pub prev_dist_pot: [f32; MAX_CARS],
    pub prev_prog_pot: [f32; MAX_CARS],
    pub prev_boost: [f32; MAX_CARS],
    pub prev_demoed: [bool; MAX_CARS],
    pub prev_ball_vel: Vec3A,
    pub first_touch_awarded: bool,
}

impl ArenaRewardState {
    pub fn reset(
        &mut self,
        num_players: usize,
        cars: &[&CarState],
        teams: &[Team],
        ball: &BallState,
        cfg: &RewardConfig,
    ) {
        self.first_touch_awarded = false;
        self.prev_ball_vel = ball.phys.vel;
        for i in 0..num_players {
            self.prev_dist_pot[i] =
                target_distance_potential(cars[i].phys.pos, ball.phys.pos, cfg.normalization_distance);
            self.prev_prog_pot[i] = ball_progress_potential(teams[i], ball.phys.pos);
            self.prev_boost[i] = cars[i].boost;
            self.prev_demoed[i] = cars[i].is_demoed;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        &mut self,
        num_players: usize,
        cars: &[&CarState],
        teams: &[Team],
        touched_step: &[bool],
        ball: &BallState,
        goal_scored: bool,
        terminal_code: i8,
        cfg: &RewardConfig,
        out_rewards_2ch: &mut [f32],
    ) {
        let mut first_touch_idx: Option<usize> = None;
        if !self.first_touch_awarded {
            for (i, &touched) in touched_step[..num_players].iter().enumerate() {
                if touched {
                    first_touch_idx = Some(i);
                    break;
                }
            }
            if first_touch_idx.is_some() {
                self.first_touch_awarded = true;
            }
        }

        let absorbing = terminal_code == TERMINAL_NORMAL;
        let scorer = if goal_scored {
            scoring_team_from_ball(ball.phys.pos)
        } else {
            Team::Blue
        };
        let ball_dv = (ball.phys.vel - self.prev_ball_vel).length();

        for i in 0..num_players {
            let r_sparse = if goal_scored {
                (if teams[i] == scorer { 1.0 } else { -1.0 }) * cfg.goal_weight
            } else {
                0.0
            };

            let dist_pot =
                target_distance_potential(cars[i].phys.pos, ball.phys.pos, cfg.normalization_distance);
            let prog_pot = ball_progress_potential(teams[i], ball.phys.pos);

            let dist_delta = (if absorbing {
                0.0
            } else {
                cfg.potential_gamma * dist_pot
            }) - self.prev_dist_pot[i];
            let prog_delta = (if absorbing {
                0.0
            } else {
                cfg.potential_gamma * prog_pot
            }) - self.prev_prog_pot[i];

            self.prev_dist_pot[i] = dist_pot;
            self.prev_prog_pot[i] = prog_pot;

            let mut r_shape =
                cfg.target_distance_weight * dist_delta + cfg.ball_progress_weight * prog_delta;

            if first_touch_idx == Some(i) {
                r_shape += cfg.first_touch_weight;
            }
            if touched_step[i] {
                if cfg.touch_weight != 0.0 {
                    r_shape += cfg.touch_weight;
                }
                if cfg.touch_accel_weight != 0.0 {
                    r_shape += cfg.touch_accel_weight * (ball_dv / 2000.0).clamp(0.0, 1.5);
                }
                if cfg.aerial_touch_weight != 0.0 && !cars[i].is_on_ground() && ball.phys.pos.z > 150.0 {
                    r_shape +=
                        cfg.aerial_touch_weight * ((ball.phys.pos.z - 150.0) / 850.0).clamp(0.0, 1.0);
                }
            }
            if cfg.boost_pickup_weight != 0.0
                && !absorbing
                && !cars[i].is_demoed
                && !self.prev_demoed[i]
            {
                let d_boost = cars[i].boost - self.prev_boost[i];
                if d_boost > 1.0 {
                    r_shape += cfg.boost_pickup_weight * (d_boost * 0.01).clamp(0.0, 1.0);
                }
            }
            self.prev_boost[i] = cars[i].boost;
            self.prev_demoed[i] = cars[i].is_demoed;

            if cfg.vel_to_ball_weight != 0.0 || cfg.face_ball_weight != 0.0 {
                let to_ball = ball.phys.pos - cars[i].phys.pos;
                let dist = to_ball.length();
                if dist > 1e-3 {
                    let dir = to_ball / dist;
                    if cfg.vel_to_ball_weight != 0.0 {
                        let v_proj = (cars[i].phys.vel.dot(dir) * INV_CAR_MAX_SPEED).clamp(-1.0, 1.0);
                        r_shape += cfg.vel_to_ball_weight * v_proj;
                    }
                    if cfg.face_ball_weight != 0.0 {
                        let f_proj = cars[i].phys.rot_mat.x_axis.dot(dir).clamp(-1.0, 1.0);
                        r_shape += cfg.face_ball_weight * f_proj;
                    }
                }
            }

            if cfg.vel_ball_to_goal_weight != 0.0 {
                let opp_y = if teams[i] == Team::Blue {
                    BACK_WALL_Y
                } else {
                    -BACK_WALL_Y
                };
                let to_goal = Vec3A::new(0.0, opp_y, 321.0) - ball.phys.pos;
                let g_dist = to_goal.length();
                if g_dist > 1e-3 {
                    let g_dir = to_goal / g_dist;
                    let bv_proj = (ball.phys.vel.dot(g_dir) * INV_BALL_MAX_SPEED).clamp(-1.0, 1.0);
                    r_shape += cfg.vel_ball_to_goal_weight * bv_proj;
                }
            }

            out_rewards_2ch[i * 2] = r_sparse;
            out_rewards_2ch[i * 2 + 1] = r_shape;
        }
        self.prev_ball_vel = ball.phys.vel;
    }
}
