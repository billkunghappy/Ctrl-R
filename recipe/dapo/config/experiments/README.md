# DAPO-CtrlG Experiment Configurations

This directory contains configuration files for DAPO-CtrlG experiments.

## Usage

To run an experiment with a specific configuration:

```bash
./dapo_ctrlg_remote_run_entry.sh <config_name>
```

**Note**: A configuration name is required. The script will show an error if no config is specified.

Examples:
```bash
# Run with the v2 configuration
./dapo_ctrlg_remote_run_entry.sh dapo_ctrlg_v2

# Run with the v3 configuration
./dapo_ctrlg_remote_run_entry.sh dapo_ctrlg_v3

# Run with the debug configuration
./dapo_ctrlg_remote_run_entry.sh dapo_ctrlg_debug
```

## Available Configurations

- `dapo_ctrlg_v2.conf` - Default configuration with exp_r=0.75, all reasoning types
- `dapo_ctrlg_v3.conf` - Higher exploration rate (exp_r=0.9) with fewer reasoning types
- `dapo_ctrlg_debug.conf` - Minimal debug configuration with backtracking only

## Configuration Format

Each configuration file should define the following variables:

- `EXPERIMENT_BASE_NAME` - Base name for the experiment
- `MODEL_PATH` - Path to the model
- `REWARD_FUNC_NAME` - Name of the reward function
- `EXP_R` - Exploration rate
- `B_EXP_R` - Batch exploration rate
- `ctrlg_variant` - CtrlG processor variant
- `ctrlg_dict_name` - CtrlG constraints dictionary name
- `ctrlg_reasoning_type_list` - JSON list of reasoning types
- `mix_constraint_types` - Constraint mixing strategy
- `REPLAY` - Whether to use replay buffer

## Creating New Configurations

1. Copy an existing configuration file
2. Modify the parameters as needed
3. Use the new config name when running the script

Example:
```bash
cp dapo_ctrlg_v2.conf my_experiment.conf
# Edit my_experiment.conf
./dapo_ctrlg_remote_run_v2.sh my_experiment
```
