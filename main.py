import argparse

from datasets import get_dataloaders
from models import build_model
from losses import (
    train_ce,
    train_ols,
    train_dml,
    train_sml,
    train_codis,
    train_kdcl,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Training script for MobileNetV3-Large / MobileOne-S0 / ResNet-18\n"
            "on CUB-200, Flowers-102, Oxford-IIIT Pets with various loss functions."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["mobilenetv3", "mobileone_s0", "resnet18"],
        help="Model type",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["cub200", "flowers102", "pets"],
        help="Dataset name",
    )
    parser.add_argument(
        "--loss",
        type=str,
        required=True,
        choices=["ce", "dml", "ols", "sml", "codis", "kdcl"],
        help="Training strategy / loss type",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--save-dir", type=str, default="./saved_models")
    parser.add_argument(
        "--data-root",
        type=str,
        default="./data",
        help="Root directory for Flowers102 / Pets. CUB-200 is expected at ./CUB_200_2011",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (different repeat index will add to this)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    train_loader, test_loader, num_classes = get_dataloaders(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        data_root=args.data_root,
    )

    def model_builder():
        return build_model(
            model_name=args.model,
            num_classes=num_classes,
            pretrained=False,
        )

    loss_name = args.loss.lower()
    if loss_name == "ce":
        train_ce(args, model_builder, train_loader, test_loader, num_classes)
    elif loss_name == "ols":
        train_ols(args, model_builder, train_loader, test_loader, num_classes)
    elif loss_name == "dml":
        train_dml(args, model_builder, train_loader, test_loader, num_classes)
    elif loss_name == "sml":
        train_sml(args, model_builder, train_loader, test_loader, num_classes)
    elif loss_name == "codis":
        train_codis(args, model_builder, train_loader, test_loader, num_classes)
    elif loss_name == "kdcl":
        train_kdcl(args, model_builder, train_loader, test_loader, num_classes)
    else:
        raise ValueError(f"Unknown loss / strategy: {loss_name}")


if __name__ == "__main__":
    main()
