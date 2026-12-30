import argparse
import csv
import os
import resource
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from deeplab import DeeplabV3
from inference_config import DEVICE, IMAGE_DIR, IMAGE_EXTENSIONS, MODEL_PATH, SAVE_DIR


def format_duration(seconds):
    seconds = max(0.0, float(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:05.2f}"
    return f"{minutes:02d}:{seconds:05.2f}"


def process_peak_rss_mb():
    # Linux reports ru_maxrss in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cuda_memory_peaks_mb(cuda_enabled):
    if not cuda_enabled:
        return 0.0, 0.0
    mib = 1024.0 ** 2
    return (
        torch.cuda.max_memory_allocated() / mib,
        torch.cuda.max_memory_reserved() / mib,
    )


def main():
    parser = argparse.ArgumentParser(description="Run document segmentation on a directory.")
    parser.add_argument("--weights", type=Path, default=Path(MODEL_PATH))
    parser.add_argument("--input-dir", type=Path, default=Path(IMAGE_DIR))
    parser.add_argument("--save-dir", type=Path, default=Path(SAVE_DIR))
    parser.add_argument("--threads", type=int, help="CPU threads for network inference")
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error("Use at least one CPU thread.")
        torch.set_num_threads(args.threads)
    input_dir = args.input_dir
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    image_paths = [
        path
        for path in sorted(input_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        print(f"No supported images found in: {input_dir}")
        return

    run_started_at = datetime.now()
    run_start = time.perf_counter()
    cuda_enabled = torch.device(DEVICE).type == "cuda" and torch.cuda.is_available()
    if cuda_enabled:
        torch.cuda.reset_peak_memory_stats()
    model_load_start = time.perf_counter()
    deeplab = DeeplabV3(model_path=args.weights)
    model_load_seconds = time.perf_counter() - model_load_start
    gpu_peak_allocated_mb, gpu_peak_reserved_mb = cuda_memory_peaks_mb(cuda_enabled)
    process_peak_mb = process_peak_rss_mb()

    timing_csv_path = save_dir / "inference_timing.csv"
    summary_path = save_dir / "inference_timing_summary.txt"
    completed = 0
    failed = 0
    inference_seconds_total = 0.0
    processing_seconds_total = 0.0

    print(f"Images: {len(image_paths)}")
    print(f"Device: {deeplab.device}")
    print(f"Model: {args.weights}, input={deeplab.input_shape}, stride={deeplab.downsample_factor}")
    print(f"Model loaded in {model_load_seconds:.3f}s")
    print(
        f"Memory after model load: RAM peak={process_peak_mb:.1f}MB, "
        f"GPU allocated peak={gpu_peak_allocated_mb:.1f}MB, "
        f"GPU reserved peak={gpu_peak_reserved_mb:.1f}MB"
    )
    print(f"Timing details: {timing_csv_path}")

    with timing_csv_path.open("w", newline="", encoding="utf-8-sig") as timing_file:
        writer = csv.DictWriter(
            timing_file,
            fieldnames=(
                "index",
                "image",
                "width",
                "height",
                "read_seconds",
                "inference_seconds",
                "save_seconds",
                "total_seconds",
                "process_peak_rss_mb",
                "gpu_peak_allocated_mb",
                "gpu_peak_reserved_mb",
                "status",
                "error",
            ),
        )
        writer.writeheader()

        try:
            for index, image_path in enumerate(image_paths, start=1):
                image_start = time.perf_counter()
                read_seconds = 0.0
                inference_seconds = 0.0
                save_seconds = 0.0
                width = 0
                height = 0
                status = "ok"
                error_message = ""
                if cuda_enabled:
                    torch.cuda.reset_peak_memory_stats()

                save_name = image_path.relative_to(input_dir).with_suffix(".png")
                save_path = save_dir / save_name
                save_path.parent.mkdir(parents=True, exist_ok=True)

                try:
                    stage_start = time.perf_counter()
                    with Image.open(image_path) as image:
                        image.load()
                        width, height = image.size
                        read_seconds = time.perf_counter() - stage_start

                        stage_start = time.perf_counter()
                        result = deeplab.detect_image(image)
                        inference_seconds = time.perf_counter() - stage_start

                    stage_start = time.perf_counter()
                    result.save(save_path)
                    save_seconds = time.perf_counter() - stage_start
                    completed += 1
                    inference_seconds_total += inference_seconds
                except Exception as error:
                    failed += 1
                    status = "failed"
                    error_message = f"{type(error).__name__}: {error}"

                total_seconds = time.perf_counter() - image_start
                processing_seconds_total += total_seconds
                image_process_peak_mb = process_peak_rss_mb()
                image_gpu_allocated_mb, image_gpu_reserved_mb = cuda_memory_peaks_mb(
                    cuda_enabled
                )
                process_peak_mb = max(process_peak_mb, image_process_peak_mb)
                gpu_peak_allocated_mb = max(gpu_peak_allocated_mb, image_gpu_allocated_mb)
                gpu_peak_reserved_mb = max(gpu_peak_reserved_mb, image_gpu_reserved_mb)
                writer.writerow(
                    {
                        "index": index,
                        "image": str(image_path.relative_to(input_dir)),
                        "width": width,
                        "height": height,
                        "read_seconds": f"{read_seconds:.6f}",
                        "inference_seconds": f"{inference_seconds:.6f}",
                        "save_seconds": f"{save_seconds:.6f}",
                        "total_seconds": f"{total_seconds:.6f}",
                        "process_peak_rss_mb": f"{image_process_peak_mb:.3f}",
                        "gpu_peak_allocated_mb": f"{image_gpu_allocated_mb:.3f}",
                        "gpu_peak_reserved_mb": f"{image_gpu_reserved_mb:.3f}",
                        "status": status,
                        "error": error_message,
                    }
                )
                timing_file.flush()

                average_seconds = processing_seconds_total / index
                eta_seconds = average_seconds * (len(image_paths) - index)
                print(
                    f"[{index}/{len(image_paths)}] {status}: {image_path.relative_to(input_dir)} | "
                    f"read={read_seconds:.3f}s, inference={inference_seconds:.3f}s, "
                    f"save={save_seconds:.3f}s, total={total_seconds:.3f}s | "
                    f"RAM peak={image_process_peak_mb:.1f}MB, "
                    f"GPU peak={image_gpu_allocated_mb:.1f}MB | "
                    f"ETA={format_duration(eta_seconds)}"
                )
                if error_message:
                    print(f"  error: {error_message}")
        except KeyboardInterrupt:
            print("\nInference interrupted by user; completed timing rows have been saved.")

    wall_seconds = time.perf_counter() - run_start
    average_inference_seconds = inference_seconds_total / completed if completed else 0.0
    average_processing_seconds = processing_seconds_total / (completed + failed) if completed + failed else 0.0
    summary = (
        f"started_at: {run_started_at.isoformat(timespec='seconds')}\n"
        f"finished_at: {datetime.now().isoformat(timespec='seconds')}\n"
        f"weights: {args.weights.resolve()}\n"
        f"input_shape: {deeplab.input_shape}\n"
        f"output_stride: {deeplab.downsample_factor}\n"
        f"threshold: {deeplab.book_threshold}\n"
        f"cpu_threads: {torch.get_num_threads()}\n"
        f"images_found: {len(image_paths)}\n"
        f"completed: {completed}\n"
        f"failed: {failed}\n"
        f"model_load_seconds: {model_load_seconds:.6f}\n"
        f"inference_seconds_total: {inference_seconds_total:.6f}\n"
        f"average_inference_seconds: {average_inference_seconds:.6f}\n"
        f"processing_seconds_total: {processing_seconds_total:.6f}\n"
        f"average_processing_seconds: {average_processing_seconds:.6f}\n"
        f"wall_seconds: {wall_seconds:.6f}\n"
        f"process_peak_rss_mb: {process_peak_mb:.3f}\n"
        f"gpu_peak_allocated_mb: {gpu_peak_allocated_mb:.3f}\n"
        f"gpu_peak_reserved_mb: {gpu_peak_reserved_mb:.3f}\n"
    )
    summary_path.write_text(summary, encoding="utf-8")
    print("\nInference summary")
    print(summary, end="")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
