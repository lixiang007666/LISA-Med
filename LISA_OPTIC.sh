#!/bin/bash
# Local/interactive equivalent of scripts/run_geolisa.slurm.
# Set TARGET_DATASETS=all to run the full 4-domain continual target stream
# (remaining A--E domains in canonical paper order), and ROUNDS=10 for
# 10-round continual adaptation.
set -euo pipefail
: "${GEOLISA_ENV:?Set GEOLISA_ENV to the conda environment path}"
: "${FUNDUS_ROOT:?Set FUNDUS_ROOT to the extracted Fundus directory}"

GEOLISA_ROOT="$(cd "$(dirname "$0")" && pwd)"
SOURCE_DATASET="${SOURCE_DATASET:-RIM_ONE_r3}"
TARGET_SPEC="${TARGET_DATASETS:-Drishti_GS}"
ROUNDS="${ROUNDS:-1}"
OUTPUT_JSON="${OUTPUT_JSON:-${GEOLISA_ROOT}/results/rim_to_drishti.json}"
read -r -a TARGET_ARRAY <<< "${TARGET_SPEC}"
if [ "${#TARGET_ARRAY[@]}" -eq 0 ]; then
  echo "TARGET_DATASETS must specify at least one target domain" >&2
  exit 1
fi

cd "${GEOLISA_ROOT}/OPTIC"
"${GEOLISA_ENV}/bin/python" lisa.py \
  --dataset-root "${FUNDUS_ROOT}" \
  --model-root "${GEOLISA_ROOT}/models" \
  --source-dataset "${SOURCE_DATASET}" \
  --target-datasets "${TARGET_ARRAY[@]}" \
  --rounds "${ROUNDS}" \
  --text-embeddings "${GEOLISA_ROOT}/models/biomedclip_optic_text.pt" \
  --semantic-backend sam \
  --sam-checkpoint "${GEOLISA_ROOT}/models/sam_vit_b_01ec64.pth" \
  --prior-path "${GEOLISA_ROOT}/models/${SOURCE_DATASET}/dgfa_prior.pt" \
  --output "${OUTPUT_JSON}" \
  --device "${DEVICE:-cuda:0}"
