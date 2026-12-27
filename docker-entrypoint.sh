#!/usr/bin/env bash
# Start command of the image.
# If $DATA_DIR/options.json exists, it first makes an environment variable from each option of that file.
# The Home Assistant Supervisor writes this file. Its variable replaces the container variable of the same name.
# As root with a PUID other than 0, it then runs itself again as the user PUID:PGID, which does the rest.
# Before that, only when $DATA_DIR/options.json exists, it gives the whole $DATA_DIR to PUID:PGID.
# If root can write $DATA_DIR and PUID:PGID cannot, it keeps root and prints a warning.
# Without UV_OVERRIDE, it runs the command at once with the packages of the image in $APP_DIR/.venv.
# With UV_OVERRIDE, it installs the locked requirements of the image with the overrides into $DATA_DIR/venv,
# and runs the command from that venv. uv reads UV_EXTRA_INDEX_URL and the other UV_* variables by itself.
set -euo pipefail

options_file="${DATA_DIR}/options.json"
if [[ -f "${options_file}" && -r "${options_file}" ]]; then
  # set -e sees a failure of python only in an assignment of its own, not inside the argument of eval
  options_env="$(python -m holos_tts.app_options "${options_file}")"
  eval "${options_env}"
elif [[ -f "${options_file}" ]]; then
  echo "WARNING: options file not readable: ${options_file}. Its options do not apply." >&2
fi

if [[ "$(id -u)" == 0 ]]; then
  puid="${PUID:-1000}"
  pgid="${PGID:-1000}"
  # a name such as "root" would pass a text comparison with 0, and the script would start itself with no end
  if [[ ! "${puid}" =~ ^[0-9]+$ || ! "${pgid}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: PUID and PGID must be numbers. PUID is '${puid}', and PGID is '${pgid}'." >&2
    exit 1
  fi
fi
# with PUID 0 the script keeps root, or it would start itself with no end
if [[ "$(id -u)" == 0 ]] && (( 10#${puid} != 0 )); then
  # only the Supervisor writes the options file, and it makes $DATA_DIR as root
  if [[ -f "${options_file}" ]]; then
    chown -R "${puid}:${pgid}" "${DATA_DIR}"
  fi
  # root can write a folder that PUID cannot write: such a container ran its server as root before, so it keeps root
  if [[ -w "${DATA_DIR}" ]] && ! setpriv --reuid "${puid}" --regid "${pgid}" --clear-groups test -w "${DATA_DIR}"; then
    echo "WARNING: ${puid}:${pgid} cannot write ${DATA_DIR}, so the server runs as root." \
      "To run it as ${puid}:${pgid}, give ${DATA_DIR} to that user. To keep root without this warning, set PUID=0." >&2
  else
    exec setpriv --reuid "${puid}" --regid "${pgid}" --clear-groups "$0" "$@"
  fi
fi

if [[ -n "${UV_OVERRIDE:-}" && ! -f "${UV_OVERRIDE}" ]]; then
  echo "WARNING: UV_OVERRIDE file not found: ${UV_OVERRIDE}. The server starts with the packages of the image." >&2
  unset UV_OVERRIDE
fi

if [[ -n "${UV_OVERRIDE:-}" ]]; then
  image_venv="${APP_DIR}/.venv"
  venv="${DATA_DIR}/venv"
  echo "UV_OVERRIDE is ${UV_OVERRIDE}. Installing the packages into ${venv}." >&2

  if [[ ! -x "${venv}/bin/python" ]]; then
    uv venv --allow-existing --python /usr/local/bin/python3 "${venv}"
  fi

  # The locked versions come from two indexes: PyPI and the PyTorch CPU index.
  # With the exact versions of the lock, uv must look for each version on all indexes.
  # wheels.txt replaces the git URLs inside the wheels from git, because the image has no git.
  # uv skips the packages that are already installed with the right version, so a restart installs nothing.
  uv pip install \
    --python "${venv}" \
    --index-strategy "${UV_INDEX_STRATEGY:-unsafe-best-match}" \
    --requirements "${APP_DIR}/locked/requirements.txt" \
    --overrides "${APP_DIR}/locked/wheels.txt" \
    --overrides "${UV_OVERRIDE}"

  export VIRTUAL_ENV="${venv}"
  export PATH="${venv}/bin:${PATH}"
  # CTranslate2 finds the CUDA libraries through LD_LIBRARY_PATH, so it must point into the venv that runs.
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH//"${image_venv}/"/"${venv}/"}"
  fi
fi

exec "$@"
