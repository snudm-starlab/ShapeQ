# Parse the full preset list before launching any runs.
read_mix_presets() {
    local csv="$1"
    local seen="," preset

    if [[ ! "$csv" =~ ^[12456](,[12456])*$ ]]; then
        echo "PRESETS must be a comma-separated list of 1, 2, 4, 5, and 6." >&2
        return 2
    fi

    IFS=',' read -r -a PRESET_LIST <<< "$csv"
    for preset in "${PRESET_LIST[@]}"; do
        if [[ "$seen" == *",$preset,"* ]]; then
            echo "PRESETS contains preset $preset more than once." >&2
            return 2
        fi
        seen+="$preset,"
    done
}
