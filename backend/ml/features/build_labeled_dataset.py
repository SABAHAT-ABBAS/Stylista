from integration import OUTPUT_DIR, build_integrated_features, ensure_output_target_safe


if __name__ == "__main__":
    ensure_output_target_safe(OUTPUT_DIR)
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    build_integrated_features(OUTPUT_DIR)
