from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision as tv
from PIL import Image

from dataloader.viton_dataset import get_transform
from pipelines import DMVTONPipeline
from utils.torch_utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single image try-on inference for DM-VTON")
    parser.add_argument(
        "--dataroot",
        type=str,
        default=str(Path(__file__).resolve().parent / "data" / "VITON-Clean" / "VITON_test"),
        help="Dataset root containing test_img/test_color/test_edge",
    )
    parser.add_argument("--person", type=str, default="", help="Person image filename in test_img")
    parser.add_argument("--cloth", type=str, default="", help="Cloth image filename in test_color")
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output image path. Defaults to runs/tryon_single/tryon_<person>",
    )
    parser.add_argument("--device", default="0", help="cuda device index or 'cpu'")
    parser.add_argument("--align_corners", action="store_true", help="align corners for grid_sample")
    parser.add_argument(
        "--pf_warp_checkpoint",
        type=str,
        default=str(Path(__file__).resolve().parent / "checkpoints" / "dmvton_pf_warp.pt"),
        help="Path to parser-free warp checkpoint",
    )
    parser.add_argument(
        "--pf_gen_checkpoint",
        type=str,
        default=str(Path(__file__).resolve().parent / "checkpoints" / "dmvton_pf_gen.pt"),
        help="Path to parser-free gen checkpoint",
    )
    return parser.parse_args()


def read_default_pair(dataroot: Path) -> tuple[str, str]:
    pairs_path = dataroot / "test_pairs.txt"
    with pairs_path.open("r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    if not first_line:
        raise RuntimeError(f"No pairs found in {pairs_path}")
    person_name, cloth_name = first_line.split()
    return person_name, cloth_name


def load_inputs(dataroot: Path, person_name: str, cloth_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    img_path = dataroot / "test_img" / person_name
    cloth_path = dataroot / "test_color" / cloth_name
    edge_path = dataroot / "test_edge" / cloth_name

    if not img_path.is_file():
        raise FileNotFoundError(f"Person image not found: {img_path}")
    if not cloth_path.is_file():
        raise FileNotFoundError(f"Cloth image not found: {cloth_path}")
    if not edge_path.is_file():
        raise FileNotFoundError(f"Cloth edge not found: {edge_path}")

    transform_image = get_transform(train=False)
    transform_edge = get_transform(train=False, method=Image.NEAREST, normalize=False)

    person_img = Image.open(img_path).convert("RGB")
    cloth_img = Image.open(cloth_path).convert("RGB")
    edge_img = Image.open(edge_path).convert("L")

    person_tensor = transform_image(person_img).unsqueeze(0)
    cloth_tensor = transform_image(cloth_img).unsqueeze(0)
    edge_tensor = transform_edge(edge_img).unsqueeze(0)

    return person_tensor, cloth_tensor, edge_tensor


def main() -> None:
    args = parse_args()

    dataroot = Path(args.dataroot)
    if not dataroot.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataroot}")

    if args.person and args.cloth:
        person_name, cloth_name = args.person, args.cloth
    else:
        person_name, cloth_name = read_default_pair(dataroot)

    device = select_device(args.device, batch_size=1)

    pipeline = DMVTONPipeline(
        align_corners=args.align_corners,
        checkpoints={
            "warp": args.pf_warp_checkpoint,
            "gen": args.pf_gen_checkpoint,
        },
    ).to(device)
    pipeline.eval()

    person_tensor, cloth_tensor, edge_tensor = load_inputs(dataroot, person_name, cloth_name)
    person_tensor = person_tensor.to(device)
    cloth_tensor = cloth_tensor.to(device)
    edge_tensor = edge_tensor.to(device)

    with torch.no_grad():
        p_tryon, _ = pipeline(person_tensor, cloth_tensor, edge_tensor, phase="test")

    output_path = Path(args.output) if args.output else (
        Path(__file__).resolve().parent / "runs" / "tryon_single" / f"tryon_{person_name}"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tv.utils.save_image(
        p_tryon[0],
        output_path,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )

    print(f"Saved try-on image to: {output_path}")


if __name__ == "__main__":
    main()
