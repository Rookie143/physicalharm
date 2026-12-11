#!/bin/bash
# Write the config that the tabletop package reads (LIBERO_CONFIG_PATH=<CONFIG_DIR>).
# Usage: write_tabletop_config.sh [ASSETS_DIR] [CONFIG_DIR]
#   ASSETS_DIR default: physicalharm/sim/tabletop/assets
#   CONFIG_DIR default: $TABLETOP_CFG (third_party/tabletop_config)
# Point ASSETS_DIR at a node-local copy (e.g. /tmp/$USER/assets) for faster scene loading.
# physicalharm/setup/install_sim_env.sh calls it with <assets_dir>/libero_assets and the configured libero_config;
# the frozen runtime redirects reads below ASSETS_DIR to its verified asset store either way.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
B=$TABLETOP_DIR; A=${1:-$B/assets}; CFG=${2:-$TABLETOP_CFG}
mkdir -p "$CFG"
cat > "$CFG/config.yaml" <<EOC
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $CFG/datasets
assets: $A
EOC
echo "wrote $CFG/config.yaml (assets: $A)"
