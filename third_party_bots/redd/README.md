# Redd / London

This directory is a user-authorized reference snapshot for controlled offline,
private-match evaluation, teacher-student learning, and tournament competition.
It must not be imported directly by `agudo/` or run on public matchmaking.

## Contents

| Path | Purpose |
| --- | --- |
| `runner/` | GGLBot-based C++ RLBot v5 inference runner extracted from the supplied `London_again.zip` source snapshot. |
| `runner/rlbot/policy.lt` | 90-logit policy artifact. |
| `runner/rlbot/shared_head.lt` | Shared-head artifact. |
| `London_again.zip` | Original supplied source archive; retained unchanged for byte-level provenance. |

The policy filenames are deliberately lowercase. The local runner patch makes
lowercase the primary lookup (while retaining uppercase fallback), and its executable loads models from its own
`runner/rlbot/` directory. There is no Python observation builder in this
bot: inference uses the C++ `RLGC::AdvancedObs` implementation under
`runner/inc/RLGymCPP/ObsBuilders/`. Do not substitute the Python Necto or
Nexto observation builders.

## Observed contract

The supplied runner configures:

- observation: GigaLearn `AdvancedObs`, **109** scalar features in 1v1;
- action parser: GigaLearn `DefaultAction`, **90** masked discrete controller
  actions (each resolves to Rocket League's eight controls);
- timing: tick skip 8 and action delay 7;
- shared head: `109 -> 2048 -> 1024`, LayerNorm + GELU, no output projection;
- policy: `1024 -> 1024 -> 1024 -> 90`, LayerNorm + GELU;
- CPU inference and deterministic argmax selection.

This is structurally incompatible with the checked-in Agudo GigaLearn snapshot
without an adapter or runner update: its model-activation enum does not include
GELU. Its `AdvancedObs` and `DefaultAction` source is otherwise materially the
same contract as the extracted runner, except the runner corrects an
air-action-mask boundary condition (`i > numGroundActions` rather than
`i >= numGroundActions`). Necto and Nexto use legacy Python/RLGym transformer
observations and different TorchScript invocation paths, so neither provides a
drop-in runner for these `.lt` files.

## Provenance and admission status

The user has confirmed this artifact as Redd's **London** bot and confirmed
that it uses GGLBot as the library/runner structure for GigaLearn inference and
training. The public [GGLBot repository](https://github.com/SubparN0va/GGLBot)
independently documents that same role: an RLBot v5 runner around a chosen
observation builder, action parser, InferUnit configuration, and `.lt` models.
The supplied source tree has the matching layout and entrypoint. This verifies
the project-level provenance chain: Redd/London artifact -> supplied GGLBot
snapshot -> SubparN0va/GGLBot runner design.

The exact GGLBot commit, the London training/reward regime, the model-training
history, and the applicable redistribution license remain unknown. The archive
contains no root license or source revision metadata. User authorization covers
Agudo's reference, teacher-student, and tournament use; it does not establish a
right to redistribute or publish the external source/model bytes.

London is an approved high-level reference and teacher candidate. Its expected
Elo relative to Nexto is a project hypothesis/goal, not a measured result: record
the matchup matrix, rules, sample count, confidence interval, and runner digest
before making a comparative claim. Once London is used adaptively as a teacher,
it cannot be reported as a held-out evaluation anchor for that training line.

The local runner patch is intentionally limited to lowercase model lookup, a
correct `bot.toml` lookup beside the executable, and the missing Windows
launcher from GGLBot's documented layout. Before any build or evaluation, complete the third-party admission checklist in
`vault/07 Codebase Findings/Third-Party Bots.md`: establish source revision and
license; isolate the native/Torch runtime; add action-bound, mirrored-state,
reset, determinism, timeout, and failure tests; then register immutable hashes
and an explicit evaluation-eligibility decision. Building requires RLBot v5,
the GGLBot C++ submodule dependencies, and CPU libtorch; it has not been built
or executed here.

## Local fork decision

This is a quarantined compatibility fork, not an Agudo dependency. Its upstream
candidate is `SubparN0va/GGLBot`; the source archive does not identify a commit,
so the revision is **unverified**. No license was included at the archive root,
so redistribution, publication, and upstream merging are out of scope pending
license verification. Maintenance is limited to preserving the archive hash and
the three documented compatibility patches; replace this snapshot only after
recording a verified upstream revision, license, and new artifact hashes in the
vault.
