# Tests on a cluster

Used by `herdr-tui-build` at `herdr-flow.sh tested`. `tested` runs the command you give it in the worktree, on the node where this lead session runs, and records its exit code against the commit.

Do not run heavy, GPU or MPI tests or compute kernels on a login node; run quick lint and unit tests there only if the site and project allow it. Check where the shell is:

```bash
command -v sbatch qsub bsub
job="${SLURM_JOB_ID:-${PBS_JOBID:-${LSB_JOBID:-${SGE_ROOT:+${JOB_ID:-}}}}}"; echo "${job:-not in an allocation}"
```

With a scheduler and no allocation, give `tested` one quoted shell line that submits the project's job script with a blocking submit and prints its log (SLURM `sbatch --wait`, PBS `qsub -W block=true`, Grid Engine `qsub -sync y`, LSF `bsub -K`), for example `"sbatch --wait job.sh && cat slurm-*.out"`. Run it as a background Bash call. The command's exit code is the gate and `RUN/test.log` is what the reviewers read. A successful submission is not a passing test, and a job that writes its output files into the worktree breaks the clean-tree check: send them to a git-ignored folder. If none of these commands exists but the host looks like a login node, ask which scheduler the site uses. If there is no job script, ask for the partition and account rather than guessing.
