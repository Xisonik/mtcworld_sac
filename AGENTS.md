# Experiment storage

Training output lives on the external ext4 disk, not on the system NVMe.

- Real directory: `/media/xiso/Storage1/xiso/mtcworld_sac/runs`
- Project path: `runs` is a symlink to that directory
- Do not store experiments on `/media/xiso/CED8A633D8A61A2B` (Windows system disk)

Each run folder holds the weights `task_*.msgpack`, replay `replay.npz`, expert observations `*.npy`, `expert_memory.npz`, `popart.npz`, `wave_pack.npz`, `metrics.json`, and `current_task_success.csv`. The registry `experiments` keeps paths under `runs/`; they keep working through the symlink.

If `/` has less than 20 GB free, move any new weights, replay buffers, and expert observations onto the Storage1 directory and leave the symlink in place. Do not move a folder while its trainer is running.


## ResearcherOS research state

`koi-research` is a local symlink to the `koi/research` worktree of this repository. That branch stores the research state used by ResearcherOS. Never commit the symlink. Commit and push research state only from the linked worktree and only to `koi/research`.
