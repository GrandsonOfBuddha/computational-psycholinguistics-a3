from src import preprocess, part1_analysis, part2_regression, part3_fobs
from src.utils import ensure_dirs, validate_input_files


def main():
    ensure_dirs()
    validate_input_files()

    merged_df = preprocess.run()
    part1_analysis.run(merged_df)
    part2_regression.run(merged_df)
    part3_fobs.run(merged_df)
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
