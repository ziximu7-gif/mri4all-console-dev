"""Reconstruct the bundled nonselective Cartesian projection GRE capture."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.gre_phantom import matrix_for_sequence


def reconstruct(capture):
    with np.load(capture, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"].item()))
        if meta.get("spatial_encoding") is False:
            raise ValueError("RF/ADC bench capture has no physical gradient encoding")
        n = matrix_for_sequence(meta["sequence_sha256"])
        if n is None:
            raise ValueError("this reconstruction expects a bundled Cartesian GRE sequence")
        if meta["mode"] not in ("simulate", "board"):
            raise ValueError("missing acquisition source")
        if not np.array_equal(data["window_offsets"], np.arange(n+1) * n):
            raise ValueError(f"expected {n} ordered phase encodes of {n} samples each")
        rx = data["rx"]
        if (rx.ndim != 2 or rx.shape not in ((8, n*n), (1, n*n))
                or not np.iscomplexobj(rx) or not np.isfinite(rx).all()):
            raise ValueError(f"expected finite complex ADC data of shape (1 or 8,{n*n})")
    kspace = rx.reshape(rx.shape[0], n, n)
    axes = (-2, -1)
    images = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace, axes=axes), axes=axes), axes=axes)
    rss = np.sqrt(np.sum(np.abs(images) ** 2, axis=0))
    return kspace, images, rss, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="NPZ from run_mri_sequence.py")
    parser.add_argument("--output", type=Path, required=True, help="new .npz for complex k-space, images and RSS")
    parser.add_argument("--png", type=Path, help="optional new grayscale .png of RSS (relative intensity)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or (args.png and args.png.suffix.lower() != ".png"):
        parser.error("use .npz for output and .png for the preview")
    if args.output.exists() or (args.png and args.png.exists()):
        parser.error("choose new output files")
    kspace, images, rss, meta = reconstruct(args.capture)
    record = dict(meta, image_axes=["ky to y", "kx to x"], nominal_fov_m=[0.24, 0.24],
                  coil_combination="root sum of squares", slice_selection="none")
    if args.png:
        from matplotlib import image as mpimg
    created = []
    try:
        with args.output.open("xb") as f:
            created.append(args.output)
            np.savez_compressed(f, kspace=kspace, coil_images=images, rss=rss,
                                metadata=json.dumps(record, ensure_ascii=True))
        if args.png:
            with args.png.open("xb") as f:
                created.append(args.png)
                zoom = 256 // rss.shape[0]
                preview = np.repeat(np.repeat(rss, zoom, axis=0), zoom, axis=1)
                mpimg.imsave(f, preview, cmap="gray", vmin=0, vmax=float(rss.max()) or 1.0,
                             origin="upper", format="png",
                             metadata={"Description": f"{meta['mode']} GRE projection, relative intensity"})
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print(f"{meta['mode']} GRE projection: {images.shape[0]} coil(s), {rss.shape} pixels, saved {args.output}")


if __name__ == "__main__":
    main()
