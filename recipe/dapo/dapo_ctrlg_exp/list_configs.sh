#!/usr/bin/env bash

# List available DAPO-CtrlG experiment configurations

echo "Available DAPO-CtrlG experiment configurations:"
echo "=============================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${SCRIPT_DIR}/../config/experiments"

if [[ -d "$CONFIG_DIR" ]]; then
    for config_file in "$CONFIG_DIR"/*.conf; do
        if [[ -f "$config_file" ]]; then
            config_name=$(basename "$config_file" .conf)
            echo ""
            echo "Configuration: $config_name"
            echo "File: $config_file"
            
            # Extract description from first comment line
            description=$(grep "^#" "$config_file" | head -1 | sed 's/^# *//')
            if [[ -n "$description" ]]; then
                echo "Description: $description"
            fi
            
            # Show key parameters
            echo "Key parameters:"
            grep -E "^(EXP_R|REWARD_FUNC_NAME|ctrlg_variant|REPLAY)=" "$config_file" | sed 's/^/  /'
        fi
    done
    
    echo ""
    echo "Usage:"
    echo "  From verl/ directory: bash recipe/dapo/dapo_ctrlg_exp/dapo_ctrlg_remote_run_entry.sh <config_name>"
    echo "  From script directory: ./dapo_ctrlg_remote_run_entry.sh <config_name>"
    echo ""
    echo "Examples:"
    echo "  bash recipe/dapo/dapo_ctrlg_exp/dapo_ctrlg_remote_run_entry.sh dapo_ctrlg_v2"
    echo "  bash recipe/dapo/dapo_ctrlg_exp/dapo_ctrlg_remote_run_entry.sh ctrlg_soft_replay_C1-1"
    echo "  bash recipe/dapo/dapo_ctrlg_exp/dapo_ctrlg_remote_run_entry.sh ctrlg_hard_replay_C5"
else
    echo "Configuration directory not found: $CONFIG_DIR"
fi
