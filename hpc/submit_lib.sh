# Shared by the submit_*.sh scripts: defines  submit <job name> <train.py arguments...>
ACCOUNT=${ACCOUNT:-cs_gy_6923-2026fa}; PARTITION=${PARTITION:-c12m85-a100-1}; RETRIES=${RETRIES:-2}
unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV   # inherited from OnDemand's Jupyter; breaks jobs on new nodes
mkdir -p logs
SCRIPT=${SCRIPT:-hpc/train.sbatch}; NEEDS=${NEEDS:-data/imdb/info.json}
[ -n "${DRY_RUN:-}" ] || [ -f "$NEEDS" ] || { echo "run hpc/setup.sh first"; exit 1; }
submit() {
  local name=$1 prev="" id dep; shift
  if [ -z "${DRY_RUN:-}" ] && [ -n "$(squeue -h -u "$USER" -n "$name" -o %i)" ]; then echo "$name is already queued"; return; fi
  for ((i = 0; i <= RETRIES; i++)); do
    dep=(); [ -z "$prev" ] || dep=(--dependency="afternotok$prev" --kill-on-invalid-dep=yes)
    cmd=(sbatch --parsable --export=ALL --account="$ACCOUNT" --partition="$PARTITION" --job-name="$name"
         --output="logs/%x-%j.out" ${dep[@]+"${dep[@]}"} "$SCRIPT" "$@")
    if [ -n "${DRY_RUN:-}" ]; then echo "${cmd[*]}"; id="dry$i"; else id=$("${cmd[@]}"); echo "$name: job ${id%%;*}"; fi
    prev+=":${id%%;*}"
  done
}
