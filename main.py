from utils.config_loader import load_config
from utils.logger import setup_logger
from src.pipeline.video_pipeline import VideoPipeline

def main():
    # Setup logger
    setup_logger(
        log_level="INFO",
        log_file="outputs/logs/system.log"
    )

    # Load config
    config = load_config("configs/config.yaml")

    # Input video
    video_path = "input.mp4"

    # Run pipeline
    pipeline = VideoPipeline(config, video_path)
    summary = pipeline.run()

    print("\n===== FINAL SUMMARY =====")
    for k, v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()