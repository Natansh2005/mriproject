#!/usr/bin/env bash
# train_brgm_ddim.sh — BRGM-DDIM latent/conditioning optimization ("training") run

set -euo pipefail

# ------------------------- EDIT THESE -------------------------
# Subject must exist in ./datasets as: ${SUBJECT_ID}-T1.nii.gz  (if DATA_FORMAT=nii)
SUBJECT_ID="IXI651-Guys-1118"      # e.g., IXI022-Guys-0701

# Data format: {nii, pth, img}
DATA_FORMAT="nii"

# If DATA_FORMAT=pth, point to your .pth tensor:
INPUT_PTH="/storage/ab_bhavesh/mriproject/model/IXI_T1_069.pth"   # used only if DATA_FORMAT=pth

# Perceptual slice orientation for loss
PERC_DIM="axial"                     # {axial, coronal, sagittal}

# GPU selection (optional)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# --------------------------------------------------------------

# --------------------- OPTIMIZATION HYPERS --------------------
START_STEPS=0
NUM_STEPS=601
LEARNING_RATE=7e-2
LAMBDA_PERC=1e4

# Corruption setup (inversion task)
CORRUPTION="mask"                    # {downsample, mask, None}
MASK_ID=9                            # you have model/mask/9.npy
DOWNSAMPLE_FACTOR=8                  # {2,4,8,16,32,64} (used if CORRUPTION=downsample)

# DDIM sampler
DDIM_NUM_TIMESTEPS=45
DDIM_ETA=0.0
K=1

# Prior schedule (if your script uses internal priors)
PRIOR_EVERY=15
PRIOR_AFTER=45

# Sampling/restarts
N_SAMPLES=3
# --------------------------------------------------------------

# ------------------------- PATHS/LOGS -------------------------
PROJECT_ROOT="/storage/ab_bhavesh/mriproject"
WORK_DIR="${PROJECT_ROOT}/work"
RUN_NAME="${SUBJECT_ID}_mask_${MASK_ID}_ddim_train"
RUN_DIR="${PROJECT_ROOT}/outputs/${RUN_NAME}"
LOG_DIR="${RUN_DIR}/logs"

mkdir -p "${WORK_DIR}/inputs" "${RUN_DIR}" "${LOG_DIR}"
cd "${PROJECT_ROOT}"

# Make repo importable for pickled modules
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/project:${PROJECT_ROOT}/project/models"

# If training from a pre-saved tensor (.pth input), copy it into work/inputs as the code expects
if [[ "${DATA_FORMAT}" == "pth" ]]; then
  if [[ ! -f "${INPUT_PTH}" ]]; then
    echo "INPUT_PTH not found: ${INPUT_PTH}" >&2
    exit 1
  fi
  cp -f "${INPUT_PTH}" "${WORK_DIR}/inputs/"
fi

# --------------------------- RUN ------------------------------
echo
echo "[$(date +'%F %T')] start training/optimization!"
echo "Subject:  ${SUBJECT_ID}  (DATA_FORMAT=${DATA_FORMAT})"
echo "Outputs:  ${RUN_DIR}"
echo "Logs:     ${LOG_DIR}"
echo "GPU(s):   ${CUDA_VISIBLE_DEVICES}"
echo

python3 "${PROJECT_ROOT}/project/BRGM_ddim.py" \
  --k="${K}" \
  --ddim_eta="${DDIM_ETA}" \
  --ddim_num_timesteps="${DDIM_NUM_TIMESTEPS}" \
  --update_latent_variables \
  --update_conditioning \
  --mean_latent_vector \
  --update_gender \
  --update_age \
  --update_brain \
  --update_ventricular \
  --prior_every="${PRIOR_EVERY}" \
  --prior_after="${PRIOR_AFTER}" \
  --start_steps="${START_STEPS}" \
  --num_steps="${NUM_STEPS}" \
  --data_format="${DATA_FORMAT}" \
  --n_samples="${N_SAMPLES}" \
  --subject_id="${SUBJECT_ID}" \
  --corruption="${CORRUPTION}" \
  --mask_id="${MASK_ID}" \
  --lambda_perc="${LAMBDA_PERC}" \
  --learning_rate="${LEARNING_RATE}" \
  --downsample_factor="${DOWNSAMPLE_FACTOR}" \
  --tensor_board_logger="${LOG_DIR}" \
  --perc_dim="${PERC_DIM}" \
  --experiment_name="${RUN_NAME}"

# -------------------------- PACKAGE ---------------------------
cd "${RUN_DIR}/.."
zip -r "${PROJECT_ROOT}/outputs/${RUN_NAME}.zip" "${RUN_NAME}"

echo
echo "[$(date +'%F %T')] done. Zipped: ${PROJECT_ROOT}/outputs/${RUN_NAME}.zip"
